from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .values import CodedValue, JoinKey, MeasureExpr

# The closed vocabulary of `Column.pii_level`. Lives here, beside the field, so the producer
# (enrichment) and the consumers (the value-index gate, and the authz clearance check) read
# one set and cannot drift -- `pii_clearance`/`pii_mask` are sets drawn from these same levels,
# so a clearance value outside this set clears nothing (M40).
PII_LEVELS: tuple[str, ...] = ("none", "pii", "phi")


def known_pii_level(stated: object) -> str | None:
    """The level `stated` names, whatever its case, or None where it names none of `PII_LEVELS`. What a model or a
    certified record states is read through this: "PHI" is an answer, and read as an unknown word it would be dropped,
    or taken for another level."""
    level = stated.strip().lower() if isinstance(stated, str) else None
    return level if level in PII_LEVELS else None


class SourceBinding(BaseModel):
    id: str
    source_id: str
    object_id: str
    source_object: str
    binding_type: str
    tenant_id: str | None = None
    freshness_ref: str | None = None
    # The source's own comment on the table (Oracle's `ALL_TAB_COMMENTS`), screened and cut.
    comment: str | None = None


class CodeScheme(BaseModel):
    """The code system a column's values are drawn from (ICD-10, NAICS, ...). Set by the
    ontology binder from observed values, never by the LLM."""
    id: str
    label: str


class ColumnEstimate(BaseModel):
    """What the source's optimizer statistics say about a column, read from its dictionary, never from its rows.

    Approximate by nature: a distinct count may be off by a few percent, and the whole is as old as `analyzed`.
    `sampled` says the statistics were read from part of the rows; `stale` is the source's own flag, None when it
    cannot say. A field is None where the source holds no such statistic.
    """
    rows: int | None = None
    distinct: int | None = None
    nulls: int | None = None
    analyzed: str | None = None
    sampled: bool | None = None
    stale: bool | None = None


class Column(BaseModel):
    id: str
    object_id: str
    name: str
    data_type: str | None = None
    semantic_type: str | None = None
    description: str | None = None
    # The source's own comment on the column (Oracle's `ALL_COL_COMMENTS`), screened and cut: a person's text, kept apart
    # from `description`, the model's.
    comment: str | None = None
    # Business names: what a company's own data dictionary calls the column, in any language, written as the dictionary
    # writes them. Laid only by a certified record that states them (`apply_certified`); no model writes them.
    names: list[str] = Field(default_factory=list)
    pii_level: str | None = None
    # M135. The levels certified personal dimensions over this column give it, beside its own --
    # added, never substituted: `pii` and `phi` are separate clearances, so one level cannot stand
    # for two, and choosing one exposed the other's data to whoever held it. Written by
    # `apply_certified`: the levels the column carried in, with the certified dimensions' added --
    # a level is never dropped by a re-apply. A certified column record's own value is not read.
    dimension_pii_levels: list[str] = Field(default_factory=list)
    # The levels reading this column takes beside the two above until somebody settles them, sorted: every sensitive
    # level where enrichment asked the model and no level came of it (`unclassified`), or the level a certified record
    # naming no reviewer states where the column has another. A level from a record that names its reviewer clears it.
    # Empty on a column no model was asked about, which is read by its own level alone.
    unsettled_pii_levels: list[str] = Field(default_factory=list)
    coded_values: list[CodedValue] = Field(default_factory=list)
    code_scheme: CodeScheme | None = None
    # Profile counts. None means "profiling did not run", never zero -- a fabricated
    # zero would make every unprofiled column look empty.
    row_count: int | None = None
    distinct_count: int | None = None
    null_count: int | None = None
    # On a two-valued or nullable-date column: partition label (`=1`, `=true`, `='Y'`, `IS NULL`)
    # -> the other columns that repeat table-wide but are unique among that partition's rows.
    # A type-2 dimension's `is_current` says `{"=1": ["customer_id"]}`. None: not measured.
    unique_within: dict[str, list[str]] | None = None
    # A column profiled from the source's statistics rather than its rows. The counts above stay None
    # for it: every reader that needs an exact count (the ENTIRELY NULL banner, the value index, join
    # inference, the fan-out guard's "unique") reads them, so none can be handed an estimate by
    # accident, and an engine predating this field reads "not profiled", as it should. A reader that
    # can use an estimate reads this field by name.
    estimate: ColumnEstimate | None = None
    # A single-column key the source declares and enforces (an enabled, validated primary key or
    # unique constraint, or a valid unique index). None: not read, as on every exactly profiled column.
    declared_unique: bool | None = None
    # The meaning fields a certified record of this column stated and laid, sorted, as
    # `apply_certified` laid them (`description`, `semantic_type`, `names`, `pii_level`, `coded_values`,
    # `code_scheme`): which of the column's meaning a person wrote. A field the model writes after is
    # no longer named. None: no record was laid on it since the field existed, which tells of no field.
    certified_fields: list[str] | None = None

    @property
    def unclassified(self) -> bool:
        """Whether enrichment asked for this column's level and none came: it has none, and is read as needing each."""
        return self.pii_level is None and bool(self.unsettled_pii_levels)

    def own_pii_levels(self) -> frozenset[str]:
        """What reading this column takes by its own level and the unsettled ones, its dimensions' aside."""
        return frozenset(level for level in (self.pii_level, *self.unsettled_pii_levels) if level and level != "none")

    def pii_levels(self) -> frozenset[str]:
        """Every level this column is read under, its own, its dimensions' and the unsettled ones, `none` aside.
        Reading it raw takes clearance for each (`sql.policy`), and any sensitive one keeps its
        values out of the index (`semantic.values`)."""
        return self.own_pii_levels() | {level for level in self.dimension_pii_levels if level and level != "none"}


class ViewDefinition(BaseModel):
    """A view's body, as the source states it.

    Structural, not semantic: discovery reports it, no LLM touches it. It exists because a
    view is the one object a governed engine cannot reason about from its columns alone --
    the rows it returns are defined by SQL held in the source, and until that SQL is in the
    snapshot a granted view over a filtered table returns unfiltered rows (M27).

    `dialect` is the SOURCE's, not the executor's: `pg_get_viewdef` returns Postgres even when
    the adapter that fetched it executes DuckDB, and parsing it as anything else silently
    mangles casts and quoting.
    """

    object_id: str
    definition: str
    dialect: str


class Dimension(BaseModel):
    id: str
    label: str
    source: str
    expr: str | None = None
    data_type: str | None = None
    semantic_type: str | None = None
    # M135. Whether the dimension holds personal data, in `PII_LEVELS` -- Verity classifies its
    # dimensions in this vocabulary (its D332). Read as a column's is: a sensitive dimension is
    # offered only to an identity cleared for its level (`select_dimensions`), and one that is a
    # bare column classifies that column (`apply_certified`). None: nothing was said.
    pii_level: str | None = None

    def expression(self) -> str:
        """What the dimension computes, as the prompt renders it: its `expr`, or its `id` where it
        has none. One reading for the prompt, the classification of its columns and the choice of
        which identities it is offered to -- three readings that disagreed (Codex on #95: a
        dimension `ssn` with no expression was shown as `ssn` and checked as nothing)."""
        return self.expr or self.id


class Metric(BaseModel):
    id: str
    label: str
    status: str
    owner: str
    grain: str
    measure: MeasureExpr
    time_dimension: str
    compatible_dimensions: list[str] = Field(default_factory=list)
    # What people call it, in any language, so a question can be matched to it.
    synonyms: list[str] = Field(default_factory=list)
    unit: str | None = None
    description: str | None = None
    # The row condition every use of the metric applies, over its base table's columns, in the source's dialect: a
    # WHERE, never folded into the aggregate, which would keep groups the condition drops.
    filter: str | None = None
    # Set upstream: whether the metric carries access rules this engine cannot enforce. A certified metric is answered by
    # its own SQL only where this says False; None (a record from before the marker) is not, which fails closed. The
    # writer path sees the metric as before either way.
    upstream_access_rules: bool | None = None


class Definition(BaseModel):
    id: str
    term: str
    domain: str
    definition: str
    # Fail-closed visibility. A definition is shown only if it is `public` (a standard whose text
    # names no table -- MPAA, ICD-10) OR it is bound to objects the identity is granted. An unbound,
    # non-public definition (a confidential internal taxonomy) is therefore visible to no one, rather
    # than to everyone as `all([]) == True` would otherwise imply.
    public: bool = False
    bound_objects: list[str] = Field(default_factory=list)
    parents: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)


class TableFacts(BaseModel):
    object_id: str
    grain: str | None = None
    gotchas: list[str] = Field(default_factory=list)
    canonical_measures: dict[str, str] = Field(default_factory=dict)  # business name -> expr
    default_time_column: str | None = None
    # What each prose fact depends on, keyed by the fact's own text (the grain or a gotcha): each
    # entry `table.column` or `table`. A fact with no entry has none recorded, which is not the
    # same as an empty list (depends on nothing); keying by text means a fact reworded after
    # enrichment loses its record rather than keeping one that describes other words (M143).
    reads: dict[str, list[str]] = Field(default_factory=dict)


class Example(BaseModel):
    question: str
    sql: str
    tables: list[str] = Field(default_factory=list)
    object_id: str
    # "certified" where a certified record supplied it, None where enrichment wrote it. Set as it is laid
    # (`feedback.lay`), never taken from a record.
    source: Literal["certified"] | None = None


class ApprovedCorrection(Example):
    """A question and the SQL a person here approved for it, under the id it has in the deployment's corrections file."""

    correction_id: str


class Relationship(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    id: str
    from_: str = Field(alias="from")
    to: str
    cardinality: str
    join_keys: list[JoinKey] = Field(default_factory=list)


class Quality(BaseModel):
    id: str
    object_id: str
    name: str
    status: str
    threshold: str
    observed_value: str


class CompatibilityProfile(BaseModel):
    source_system: str
    source_version: str
    mapping_status: str
    lossless_concepts: list[str] = Field(default_factory=list)
    lossy_concepts: list[str] = Field(default_factory=list)
    unsupported_concepts: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvaluationCase(BaseModel):
    id: str
    question: str
    # Ground truth is a QUERY, not a string. Result-based grading means any query returning
    # the same facts is correct -- a gold string cannot express that (spec 6.9).
    gold_sql: str | None = None
    answerable: bool = True  # False: the right behaviour is to defer, not to answer
    db_id: str | None = None  # which source this question targets; None = the single/default source
    expected_answer: str | None = None  # human-readable documentation; never graded against
    metric_id: str | None = None
    dimensions: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class Skill(BaseModel):
    id: str
    question: str
    sql: str
    dialect: str
    source_id: str
    approval_ref: str | None = None


class Job(BaseModel):
    id: str
    source_id: str
    kind: str
    status: str
    # WHY, when the status alone cannot say. A job records that something failed; without this the
    # cause survives only in the log of the run that produced it, and a snapshot outlives its run
    # -- so a reader months later can see THAT a column was not measured and never learn whether
    # it was temp space, a privilege, or a driver fault (**M73**). Optional and defaulted, so every
    # snapshot written before it parses unchanged, and `content_version` hashes no job detail (only
    # two job statuses), so adding it invalidates no cached model.
    detail: str | None = None
    tenant_id: str | None = None
    checkpoints: list[str] = Field(default_factory=list)
    attempts: int = 0
    max_attempts: int = 1


class CertifiedRef(BaseModel):
    """Which certified version supplied a piece of meaning in this snapshot.

    M24: `apply_certified` applied `rec.payload` and dropped `rec.envelope`, so mnemiq carried the
    CONTENT of a certified record and could not say which VERSION produced it -- and an emitted
    trace could therefore never name what it relied on. Verity D131 is the mirror: it kept the
    reference at ingest and threw it away.

    Deliberately a list of typed refs rather than a `{object_id: version}` dict. `object_id` does
    not identify a record -- `loss_ratio` is legitimately both the metric and the glossary
    definition (Verity D124 was exactly that mistake) -- and this shape is already the wire type
    the trace carries, so it crosses without translation.
    """

    object_type: str
    object_id: str
    version_hash: str


class Place(BaseModel):
    """A source's database, as far as one can be told from another: where it was reached, and what it calls itself. Never who
    connected, nor how (`mnemiq.adapters.place`)."""

    kind: str
    source_schema: str | None = None
    # A path, or host, port and the rest of what says where, as given. None where the connection string could not be read,
    # and empty where it left them all out: the client's defaults.
    address: dict[str, str] | None = None
    # As the database itself says when asked: an Oracle one its container's name and its own. None where it was not.
    database: str | None = None


class Snapshot(BaseModel):
    version: str
    source_id: str
    created_at: str
    # The version of the OntologyRecords this snapshot was enriched against (local digest merged
    # with governed/certified schemes). Folded into `content_version` so a shifted ontology
    # vocabulary invalidates the enrichment even when it does not alter any column's `code_scheme`
    # (which carries only the scheme id/label, never concept content). Empty = no ontology.
    ontology_version: str = ""
    columns: list[Column] = Field(default_factory=list)
    # Structural, and part of what the snapshot ASSERTS about the source: change a view's body
    # and the rows it returns change, so this is folded into `content_version` alongside the
    # columns rather than treated as bookkeeping.
    views: list[ViewDefinition] = Field(default_factory=list)
    dimensions: list[Dimension] = Field(default_factory=list)
    metrics: list[Metric] = Field(default_factory=list)
    definitions: list[Definition] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    source_bindings: list[SourceBinding] = Field(default_factory=list)
    qualities: list[Quality] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    jobs: list[Job] = Field(default_factory=list)
    compatibility_profiles: list[CompatibilityProfile] = Field(default_factory=list)
    table_facts: list[TableFacts] = Field(default_factory=list)
    examples: list[Example] = Field(default_factory=list)
    # Beside the examples and never among them: a question of these can name a person, and an engine from before the field
    # offers what `examples` holds as starter questions. That engine passes over this.
    corrections: list[ApprovedCorrection] = Field(default_factory=list)
    # A digest of the distinct values enrichment harvested into the value index (`semantic.values.value_index_digest`),
    # which lives outside the snapshot: content, so a value replaced at the source moves `content_version` as a value
    # kept in `coded_values` does. None where none were harvested, and on a snapshot enriched before the field, whose
    # version stays as it was.
    value_index_digest: str | None = None
    # The database this was made from, and for a copy the one it is a copy of. Content: what the snapshot says holds for that
    # database alone, and the result cache is keyed by its version. Empty for one from before the field, whose version stays
    # as it was, and for one that holds tables of an earlier run that did not say.
    made_from: list[Place] = Field(default_factory=list)
    # PROVENANCE, not content: which certified versions supplied the meaning above. Deliberately
    # absent from `content_version`'s body, so two snapshots asserting the same meaning from
    # different record versions still share a cache entry (M24).
    certified_refs: list[CertifiedRef] = Field(default_factory=list)
    # Which inputs `version` covers: `VERSION_SCHEME` in `enrichment.pipeline` when the store saved a snapshot whose
    # version is what `content_version` computes for it, else 1, as for every row an earlier engine wrote. Bookkeeping,
    # not content, so not hashed.
    version_scheme: int = 1

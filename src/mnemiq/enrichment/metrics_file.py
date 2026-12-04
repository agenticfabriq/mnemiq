"""An operator's metrics file: the metrics, dimensions and relationships a deployment defines itself.

Certified metrics come from Verity's records; a deployment without them, or with meaning Verity does not hold, names
its own here (`MNEMIQ_METRICS_PATH`). The file is read at enrich, like the operator's dictionary, and laid over the
snapshot after the certified records. Nothing in it is ever certified: no certified reference is stamped for it, so
`certified_metric_ids` reads every metric from it as imported, and an answer says so.

The file is refused whole when it names anything the snapshot cannot resolve: a table, a column an expression reads,
another relation an expression reads, a dimension, a join key, or an id the snapshot already holds. Half a metric set
answers some questions by a definition and others by guesswork, with nothing to tell them apart.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import sqlglot
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlglot import exp

from mnemiq.contract import PII_LEVELS, Snapshot
from mnemiq.contract.semantic import Dimension, Metric, Relationship
from mnemiq.semantic.expr_columns import expression_scope


_CARDINALITIES = frozenset({"many_to_one", "one_to_one", "one_to_many", "many_to_many"})


class MetricsFileError(ValueError):
    """The metrics file cannot be used. The message names the item and the reason, never a value from the data."""


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    metrics: list[Metric] = Field(default_factory=list)
    dimensions: list[Dimension] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)


@dataclass(frozen=True)
class ImportedSemantics:
    metrics: tuple[Metric, ...]
    dimensions: tuple[Dimension, ...]
    relationships: tuple[Relationship, ...]


def load_metrics_file(path: str | Path) -> ImportedSemantics:
    """The file's parts, in the contract's own shapes. Refused when it cannot be read or is not in that shape; a shape
    error names where in the file, never what it held."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise MetricsFileError(f"the metrics file {path} cannot be read: {exc.strerror or type(exc).__name__}") from None
    try:
        parsed = _File.model_validate_json(text)
    except ValidationError as exc:
        where = "; ".join(f"{'.'.join(str(part) for part in error['loc']) or 'the file'} ({error['type']})"
                          for error in exc.errors()[:5])
        raise MetricsFileError(f"the metrics file {path} is not in the contract's shape: {where}") from None
    return ImportedSemantics(tuple(parsed.metrics), tuple(parsed.dimensions), tuple(parsed.relationships))


def apply_metrics_file(snapshot: Snapshot, imported: ImportedSemantics, *, dialect: str) -> Snapshot:
    """`snapshot` with the file's metrics, dimensions and relationships appended, once every name in them resolves
    against it; `MetricsFileError` naming the first that does not, with `snapshot` unchanged. Expressions are read in
    `dialect`, the source's, as the engine will run them."""
    tables: dict[str, set[str]] = {}
    spelled: dict[str, str] = {}  # each table's id as the snapshot spells it, by its folded name
    for column in snapshot.columns:
        tables.setdefault(column.object_id.lower(), set()).add(column.name.lower())
        spelled.setdefault(column.object_id.lower(), column.object_id)

    for kind, items, held in (("metric", imported.metrics, snapshot.metrics),
                              ("dimension", imported.dimensions, snapshot.dimensions),
                              ("relationship", imported.relationships, snapshot.relationships)):
        counts = Counter(item.id for item in items)
        if repeated := next((item_id for item_id, n in counts.items() if n > 1), None):
            raise MetricsFileError(f"{kind} '{repeated}' appears more than once in the metrics file")
        held_ids = {item.id for item in held}
        if clash := next((item.id for item in items if item.id in held_ids), None):
            raise MetricsFileError(f"{kind} '{clash}' is already in the snapshot; the metrics file may not replace it")

    def table_of(what: str, table: str) -> set[str]:
        if table.lower() not in tables:
            raise MetricsFileError(f"{what}: table '{table}' is not in the snapshot")
        if spelled[table.lower()] != table:
            # The engine matches table ids exactly when it selects and joins: another spelling would never be offered.
            raise MetricsFileError(f"{what}: table '{table}' is spelled '{spelled[table.lower()]}' in the snapshot")
        return tables[table.lower()]

    def reads_own(what: str, part: str, expr: str, table: str, *, aggregate: bool = False) -> None:
        # Every column the parser reads must be one of the table's. `columns_read` is not used here: where no column
        # parses it reads the whole spelling (`count(*)`), which suits a raw-read check and not a name check.
        names = table_of(what, table)
        if expression_scope(expr, table) == "foreign":
            raise MetricsFileError(f"{what}: its {part} reads outside its base table '{table}'")
        try:
            node = sqlglot.parse_one(expr, read=dialect)
        except sqlglot.errors.SqlglotError:
            node = None
        if node is None:
            raise MetricsFileError(f"{what}: its {part} cannot be read as {dialect} SQL over table '{table}'")
        if node.find(exp.Select) is not None:
            raise MetricsFileError(f"{what}: its {part} holds a subquery, which a metric's SQL cannot be built with")
        if aggregate and node.find(exp.AggFunc) is None:
            raise MetricsFileError(f"{what}: its measure has no aggregate (SUM, COUNT, AVG, ...): a metric is a measure")
        for column in node.find_all(exp.Column):
            if column.table and column.table.lower() != table.lower():
                raise MetricsFileError(f"{what}: its {part} reads outside its base table '{table}'")
            if column.name.lower() not in names:
                raise MetricsFileError(
                    f"{what}: its {part} reads '{column.name}', which table '{table}' does not have")

    for dimension in imported.dimensions:
        reads_own(f"dimension '{dimension.id}'", "expression", dimension.expression(), dimension.source)
        if dimension.pii_level is not None and dimension.pii_level not in PII_LEVELS:
            raise MetricsFileError(f"dimension '{dimension.id}': its personal-data level is not one of "
                                   f"{', '.join(PII_LEVELS)}")

    for relationship in imported.relationships:
        what = f"relationship '{relationship.id}'"
        left, right = table_of(what, relationship.from_), table_of(what, relationship.to)
        if not relationship.join_keys:
            raise MetricsFileError(f"{what}: it has no join keys")
        if relationship.cardinality not in _CARDINALITIES:
            raise MetricsFileError(f"{what}: its cardinality is not one of {', '.join(sorted(_CARDINALITIES))}")
        for key in relationship.join_keys:
            for name, names, table in ((key.left, left, relationship.from_), (key.right, right, relationship.to)):
                if name.lower() not in names:
                    raise MetricsFileError(f"{what}: its key '{name}' is not a column of table '{table}'")

    dimension_ids = {d.id for d in snapshot.dimensions} | {d.id for d in imported.dimensions}
    for metric in imported.metrics:
        what = f"metric '{metric.id}'"
        source = metric.measure.source
        reads_own(what, "expression", metric.measure.expr, source, aggregate=True)
        if metric.filter is not None:
            reads_own(what, "filter", metric.filter, source)
        if metric.time_dimension.lower() not in table_of(what, source):
            raise MetricsFileError(
                f"{what}: its time dimension '{metric.time_dimension}' is not a column of table '{source}'")
        if missing := next((d for d in metric.compatible_dimensions if d not in dimension_ids), None):
            raise MetricsFileError(f"{what}: its dimension '{missing}' is defined neither in the file nor in the snapshot")

    # A personal dimension makes every column it reads require its clearance, as a certified one does: hiding the
    # dimension alone would leave the column open to the writer by name.
    from mnemiq.enrichment.certified import _classify_dimension_columns

    columns, _ = _classify_dimension_columns(list(snapshot.columns), list(imported.dimensions))
    return snapshot.model_copy(update={
        "columns": columns,
        "metrics": [*snapshot.metrics, *imported.metrics],
        "dimensions": [*snapshot.dimensions, *imported.dimensions],
        "relationships": [*snapshot.relationships, *imported.relationships],
    }, deep=True)

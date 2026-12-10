"""What the metric step is offered for one question and one identity.

The metrics are the packet's: `select_metrics` has already kept only those over retrieved tables whose expression,
filter and time column the identity reads raw. A metric carrying access rules enforced upstream is left out, since
this engine cannot enforce them on SQL it builds; the writer path still sees it.

A metric's dimensions are not limited to the retrieved tables: a lineage filter ("for this batch") names a table the
question never retrieved. Each is offered when its table is reached from the metric's base by `join_path`, the identity
is granted every table on the way, and the dimension passes the checks `select_dimensions` makes (its personal-data
level, every column it reads raw). Where the engine holds a dimension's values (one column the value index covers),
they ride with it, so the step can pick a value that exists, unless the request may not be shown what enrichment read
from that table's rows (`_known_values`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from mnemiq.authz.grants import GrantSet, values_shown
from mnemiq.contract import Metric, Snapshot
from mnemiq.contract.semantic import Dimension, Relationship
from mnemiq.metrics.joins import JoinRefusal, join_path
from mnemiq.semantic.measures import read_raw, select_dimensions
from mnemiq.semantic.retrieval import ContextPacket, known_relationships


@dataclass(frozen=True)
class OfferedDimension:
    dimension: Dimension
    path: tuple[Relationship, ...]  # from the metric's base table to the dimension's; empty on the base itself
    values: tuple[str, ...]  # the values the engine holds for it; empty when it holds none


@dataclass(frozen=True)
class OfferedMetric:
    metric: Metric
    provenance: Literal["certified", "imported"]
    dimensions: tuple[OfferedDimension, ...]
    time_dimension: str  # a column of the base table


@dataclass(frozen=True)
class Offer:
    metrics: tuple[OfferedMetric, ...]


@dataclass(frozen=True)
class MetricUse:
    """A metric an answer was computed from, and whether a certified record supplied it."""

    id: str
    provenance: Literal["certified", "imported"]


def build_offer(packet: ContextPacket, snapshot: Snapshot, grants: GrantSet, values) -> Offer | None:
    """The offer, or None when no metric is offered. `values` answers `values(object_id, column) -> list[str]`, as
    the engine's value index does; a dimension's values ride with it only where the request may be shown what was
    harvested from its table (`_known_values`), by the grants and, in direct mode, the packet's `withheld`."""
    relationships = known_relationships(snapshot) or ()
    dimensions = {d.id: d for d in snapshot.dimensions}
    offered = []
    columns = {(c.object_id, c.name.lower()): c for c in snapshot.columns}

    def raw(table: str, column: str) -> bool:
        found = columns.get((table, column.lower()))
        return found is not None and read_raw(found, grants)

    for metric in packet.metrics:
        certified = metric.id in packet.certified_metrics
        if metric.upstream_access_rules is True or (certified and metric.upstream_access_rules is None):
            continue  # rules this engine cannot enforce, or no word that there are none
        base = metric.measure.source
        if not raw(base, metric.time_dimension):
            continue  # the window and a time breakdown read it: a column of the base table this identity reads raw
        kept = []
        for dimension_id in metric.compatible_dimensions:
            dimension = dimensions.get(dimension_id)
            if dimension is None:
                continue
            path = join_path(base, dimension.source, relationships)
            if isinstance(path, JoinRefusal):
                continue
            if not all(grants.allows(table) for table in (base, *(step.to for step in path))):
                continue
            if not all(raw(step.from_, key.left) and raw(step.to, key.right) for step in path for key in step.join_keys):
                continue  # a join key this identity may not read raw would make the decider refuse the answer
            if not select_dimensions([dimension.source], [dimension], grants, columns=snapshot.columns):
                continue
            kept.append(OfferedDimension(dimension, path,
                                         _known_values(dimension, snapshot, values, grants, packet.withheld)))
        offered.append(OfferedMetric(
            metric=metric, provenance="certified" if certified else "imported",
            dimensions=tuple(kept), time_dimension=metric.time_dimension))
    return Offer(tuple(offered)) if offered else None


def _known_values(dimension: Dimension, snapshot: Snapshot, values, grants: GrantSet,
                  withheld: Callable[[str], bool] | None) -> tuple[str, ...]:
    """The value index's values when the dimension is one column of its table and the identity may be shown values
    harvested from that table, else none: `values_shown` (not withheld, and under no row filter, since the harvest read
    every row), and in direct mode not `withheld` either, the packet's (`ContextPacket.withheld`), by which the cards
    and the examples withhold a view whose lineage reaches a filtered table, a table whose lookup-grounded code list
    carries such a table's labels, and every object where no view's lineage can be read."""
    if not values_shown(grants, dimension.source):
        return ()
    spelled = dimension.expression().strip().lower()
    column = next((c for c in snapshot.columns
                   if c.object_id.lower() == dimension.source.lower() and c.name.lower() == spelled), None)
    if column is None or (withheld is not None and withheld(column.object_id)):
        return ()
    return tuple(values.values(column.object_id, column.name))

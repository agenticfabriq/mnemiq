"""How a metric's base table reaches a dimension on another table: along declared relationships, by Verity's rules.

Verity's compiler plans joins breadth-first from the base, following a relationship only from its `from` table to its
`to` table, skipping one with no join keys, never revisiting a table on a path, and keeping every path of the shortest
length: none is a missing path, more than one is ambiguous. The same rules here, so a certified metric joins the same
way in both products. One rule Verity does not apply is added after the search, never inside it: a step whose
cardinality is not to-one would repeat the base table's rows and inflate a sum or a count, so it is refused. Applied
after the search, it can only refuse a path Verity takes, never choose one Verity would not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from mnemiq.contract.semantic import Relationship

_TO_ONE = frozenset({"many_to_one", "one_to_one"})


@dataclass(frozen=True)
class JoinRefusal:
    reason: Literal["no_path", "ambiguous", "not_to_one"]
    target: str


def join_path(base: str, target: str, relationships: Sequence[Relationship]) -> tuple[Relationship, ...] | JoinRefusal:
    """The relationships from `base` to `target`, in order; empty when they are the same table."""
    if base == target:
        return ()
    shortest: list[tuple[Relationship, ...]] = []
    frontier: list[tuple[str, tuple[Relationship, ...], frozenset[str]]] = [(base, (), frozenset({base}))]
    while frontier and not shortest:
        reached = []
        for table, path, seen in frontier:
            for relationship in relationships:
                if relationship.from_ != table or not relationship.join_keys or relationship.to in seen:
                    continue
                step = (*path, relationship)
                if relationship.to == target:
                    shortest.append(step)
                else:
                    reached.append((relationship.to, step, seen | {relationship.to}))
        frontier = reached
    if not shortest:
        return JoinRefusal(reason="no_path", target=target)
    if len(shortest) > 1:
        return JoinRefusal(reason="ambiguous", target=target)
    (path,) = shortest
    if any(relationship.cardinality not in _TO_ONE for relationship in path):
        return JoinRefusal(reason="not_to_one", target=target)
    return path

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
    # One join declared twice (a foreign key found by inference and certified again, under two ids) is one edge, not
    # two ways to the same table. Where the copies disagree, the to-many one is kept, so the to-one rule still refuses.
    edges: dict[tuple, Relationship] = {}
    for relationship in relationships:
        if not relationship.join_keys:
            continue
        key = (relationship.from_, relationship.to,
               frozenset((k.left.lower(), k.right.lower()) for k in relationship.join_keys))
        held = edges.get(key)
        if held is None or (held.cardinality in _TO_ONE and relationship.cardinality not in _TO_ONE):
            edges[key] = relationship
    leaving: dict[str, list[Relationship]] = {}
    for relationship in edges.values():
        leaving.setdefault(relationship.from_, []).append(relationship)
    # Level by level: how many shortest paths reach each table (one, or more than one), and the step that first did.
    # Linear in the relationships, where listing every path grows with each fork.
    paths: dict[str, int] = {base: 1}
    step_to: dict[str, Relationship] = {}
    level = [base]
    while level and target not in paths:
        reached: dict[str, int] = {}
        for table in level:
            for relationship in leaving.get(table, ()):
                if relationship.to in paths:
                    continue  # reached by a shorter path already
                reached[relationship.to] = min(2, reached.get(relationship.to, 0) + paths[table])
                step_to.setdefault(relationship.to, relationship)
        paths.update(reached)
        level = list(reached)
    if target not in paths:
        return JoinRefusal(reason="no_path", target=target)
    if paths[target] > 1:
        return JoinRefusal(reason="ambiguous", target=target)
    path: list[Relationship] = []
    table = target
    while table != base:
        path.append(step_to[table])
        table = step_to[table].from_
    if any(relationship.cardinality not in _TO_ONE for relationship in path):
        return JoinRefusal(reason="not_to_one", target=target)
    return tuple(reversed(path))

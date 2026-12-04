"""A metric reaches a dimension on another table along declared relationships, as Verity's compiler does: only from a
relationship's `from` table to its `to` table, the shortest way, refused when two ways tie or none exists. One rule
Verity does not apply: a step onto a many side is refused, so mnemiq may refuse where Verity joins, never the reverse."""

from __future__ import annotations

from mnemiq.contract.semantic import Relationship
from mnemiq.metrics.joins import JoinRefusal, join_path


def _rel(rel_id: str, from_: str, to: str, cardinality: str = "many_to_one", keys=(("k", "k"),)) -> Relationship:
    return Relationship(id=rel_id, from_=from_, to=to, cardinality=cardinality,
                        join_keys=[{"left": left, "right": right} for left, right in keys])


LINEAGE = [_rel("inspection_lot", "inspection", "lot"), _rel("lot_batch", "lot", "batch"),
           _rel("inspection_station", "inspection", "station")]


def _ids(path) -> list[str]:
    return [r.id for r in path]


def test_the_base_itself_needs_no_join():
    assert join_path("inspection", "inspection", LINEAGE) == ()


def test_a_direct_parent_is_one_step():
    assert _ids(join_path("inspection", "station", LINEAGE)) == ["inspection_station"]


def test_a_three_table_lineage_is_two_steps():
    assert _ids(join_path("inspection", "batch", LINEAGE)) == ["inspection_lot", "lot_batch"]


def test_a_relationship_is_never_walked_backwards():
    assert join_path("batch", "inspection", LINEAGE) == JoinRefusal(reason="no_path", target="inspection")


def test_two_shortest_paths_are_ambiguous():
    tied = [*LINEAGE, _rel("inspection_batch_by_shift", "inspection", "shift"), _rel("shift_batch", "shift", "batch")]
    assert join_path("inspection", "batch", tied) == JoinRefusal(reason="ambiguous", target="batch")


def test_two_relationships_between_one_pair_are_ambiguous():
    doubled = [*LINEAGE, _rel("inspection_station_again", "inspection", "station", keys=(("k2", "k2"),))]
    assert join_path("inspection", "station", doubled) == JoinRefusal(reason="ambiguous", target="station")


def test_a_longer_path_loses_to_a_shorter_one():
    with_direct = [*LINEAGE, _rel("inspection_batch", "inspection", "batch")]
    assert _ids(join_path("inspection", "batch", with_direct)) == ["inspection_batch"]


def test_a_relationship_with_no_keys_is_skipped():
    keyless = [_rel("inspection_lot", "inspection", "lot", keys=()), _rel("lot_batch", "lot", "batch")]
    assert join_path("inspection", "batch", keyless) == JoinRefusal(reason="no_path", target="batch")


def test_a_to_many_step_is_refused():
    fanning = [_rel("inspection_lot", "inspection", "lot", cardinality="one_to_many"), _rel("lot_batch", "lot", "batch")]
    assert join_path("inspection", "batch", fanning) == JoinRefusal(reason="not_to_one", target="batch")


def test_the_to_many_rule_never_finds_another_path():
    # Verity would join along the shorter, to-many path; mnemiq refuses rather than take the longer to-one one, which
    # Verity would not, so the two never join differently.
    both = [_rel("inspection_batch", "inspection", "batch", cardinality="many_to_many"), *LINEAGE]
    assert join_path("inspection", "batch", both) == JoinRefusal(reason="not_to_one", target="batch")


def test_one_to_one_is_a_to_one_step():
    assert _ids(join_path("inspection", "detail", [_rel("inspection_detail", "inspection", "detail",
                                                        cardinality="one_to_one")])) == ["inspection_detail"]


# --- final review: one join declared twice is one join; the search stays linear -------------------------------------


def test_one_join_declared_twice_is_one_path():
    twice = [*LINEAGE, _rel("inspection_lot_certified", "inspection", "lot")]
    assert len(join_path("inspection", "batch", twice)) == 2


def test_a_join_declared_twice_with_a_to_many_copy_is_refused():
    twice = [*LINEAGE, _rel("inspection_lot_wide", "inspection", "lot", cardinality="one_to_many")]
    assert join_path("inspection", "batch", twice) == JoinRefusal(reason="not_to_one", target="batch")


def test_a_dense_graph_with_no_path_is_searched_quickly():
    import time

    layers = [[f"t{layer}_{i}" for i in range(6)] for layer in range(14)]
    dense = [_rel(f"{a}-{b}", a, b) for upper, lower in zip(layers, layers[1:]) for a in upper for b in lower]
    started = time.monotonic()
    assert join_path("t0_0", "nowhere", dense) == JoinRefusal(reason="no_path", target="nowhere")
    assert time.monotonic() - started < 2.0

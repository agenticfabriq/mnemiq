"""A federated build replaces each member's values under the source `federated`: copied from the member's current value
generation, never moved, in one transaction.

Moved, a member's rows left its own source, and an earlier build's `federated` rows were never cleared: a value
replaced or withdrawn at a member stayed readable after the next build, an emptied member kept its old values, and a
column a member later classified sensitive kept its values under `federated`.
"""
from __future__ import annotations

import logging

import pytest

from mnemiq.config import SourceSpec
from mnemiq.contract import Column, Snapshot
from mnemiq.contract.semantic import Job
from mnemiq.semantic.values import ValueIndex, value_index_digest, write_value_index
from mnemiq.store import federated_build
from mnemiq.store.bootstrap import init_store
from mnemiq.store.federated_build import _federate_value_index
from mnemiq.superset.settings import SUPERSET_SOURCE_JOB


def _spec(source_id: str, catalog: str) -> SourceSpec:
    return SourceSpec(id=source_id, kind="sqlite", target="x", catalog=catalog, schema="main")


def _member(con, source_id: str, version: str, rows, *, write=True, jobs=()) -> Snapshot:
    """A member's snapshot keyed by `rows`, and, with `write`, those rows written as its generation."""
    digest = value_index_digest(rows)
    if write:
        write_value_index(con, source_id, rows, generation=digest)
    return Snapshot(version=version, source_id=source_id, created_at="t", value_index_digest=digest, jobs=list(jobs))


def _federated(con) -> set[tuple[str, str, str]]:
    return set(con.execute("SELECT object_id, column_name, value_text FROM value_index WHERE source_id = 'federated'"
                           ).fetchall())


@pytest.fixture
def con(tmp_path):
    store = init_store(str(tmp_path / "s.duckdb"))
    ValueIndex(store)  # the table, as any reader leaves it
    return store


def test_a_second_build_serves_a_members_new_values_only(con):
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v1", [("depot", "city", "old")]))])
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v2", [("depot", "city", "new")]))])
    assert _federated(con) == {("pg.depot", "city", "new")}


def test_an_unchanged_member_keeps_its_values_across_builds(con):
    b = _member(con, "b", "w1", [("shop", "region", "north")])
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v1", [("depot", "city", "old")])),
                                (_spec("b", "ops"), b)])
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v2", [("depot", "city", "new")])),
                                (_spec("b", "ops"), b)])
    assert _federated(con) == {("pg.depot", "city", "new"), ("ops.shop", "region", "north")}


def test_members_keep_their_own_rows(con):
    a = _member(con, "a", "v1", [("depot", "city", "old")])
    _federate_value_index(con, [(_spec("a", "pg"), a)])
    assert ValueIndex(con, source_id="a").at(a.value_index_digest).contains("depot", "city", "old")


def test_an_emptied_member_has_none(con):
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v1", [("depot", "city", "old")]))])
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v2", []))])
    assert _federated(con) == set()


def test_a_member_dropped_from_the_federation_has_none(con):
    a = _member(con, "a", "v1", [("depot", "city", "old")])
    _federate_value_index(con, [(_spec("a", "pg"), a), (_spec("b", "ops"), _member(con, "b", "w1", [("shop", "region", "n")]))])
    _federate_value_index(con, [(_spec("a", "pg"), a)])
    assert _federated(con) == {("pg.depot", "city", "old")}


@pytest.mark.parametrize("digest", ["moved", None])
def test_a_member_whose_rows_an_older_build_moved_keeps_them_and_is_named(con, caplog, digest):
    """No rows under the member for its generation, which is not the empty harvest's: a store the old code built moved
    them away, or a snapshot from before digests holds none. Kept, never wiped, and said."""
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'pg.depot', 'city', 'kept')")
    member = Snapshot(version="v1", source_id="a", created_at="t", value_index_digest=digest)
    with caplog.at_level(logging.WARNING, logger="mnemiq.store.federated_build"):
        _federate_value_index(con, [(_spec("a", "pg"), member)])
    assert _federated(con) == {("pg.depot", "city", "kept")}
    assert any("'a'" in r.getMessage() and "re-enrich" in r.getMessage() for r in caplog.records), caplog.text


def test_a_member_enriched_through_superset_has_its_rows_deleted_and_it_is_said(con, caplog):
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'pg.depot', 'city', 'stale')")
    member = Snapshot(version="v1", source_id="a", created_at="t",
                      jobs=[Job(id=SUPERSET_SOURCE_JOB, source_id="a", kind="superset", status="done")])
    with caplog.at_level(logging.WARNING, logger="mnemiq.store.federated_build"):
        _federate_value_index(con, [(_spec("a", "pg"), member)])
    assert _federated(con) == set()
    assert any("'a'" in r.getMessage() and "Superset" in r.getMessage() for r in caplog.records), caplog.text


def test_catalogs_that_are_patterns_or_prefixes_replace_only_their_own_rows(con):
    """`p_g` is no pattern for `pxg`; `a` owns `a.T` and `a.b` owns `a.b.U`, the longest catalog its id starts with. `a.b`
    holds no rows of its own (an older build moved them), so its row survives `a`'s replacement only if `a.b` owns it."""
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'a.b.U', 'code', 'ab-moved')")
    kept = [(_spec("x", "pxg"), _member(con, "x", "x1", [("depot", "city", "pxg-1")])),
            (_spec("ab", "a.b"), _member(con, "ab", "ab1", [("U", "code", "ab-moved")], write=False))]
    _federate_value_index(con, [(_spec("u", "p_g"), _member(con, "u", "u1", [("depot", "city", "pg-1")])),
                                (_spec("a", "a"), _member(con, "a", "a1", [("T", "code", "a-1")])), *kept])
    _federate_value_index(con, [(_spec("u", "p_g"), _member(con, "u", "u2", [("depot", "city", "pg-2")])),
                                (_spec("a", "a"), _member(con, "a", "a2", [("T", "code", "a-2")])), *kept])
    assert _federated(con) == {("p_g.depot", "city", "pg-2"), ("pxg.depot", "city", "pxg-1"),
                               ("a.T", "code", "a-2"), ("a.b.U", "code", "ab-moved")}


def test_a_build_that_fails_part_way_leaves_the_federations_values_as_they_were(con, monkeypatch):
    first = [(_spec("a", "pg"), _member(con, "a", "v1", [("depot", "city", "old")])),
             (_spec("b", "ops"), _member(con, "b", "w1", [("shop", "region", "north")]))]
    _federate_value_index(con, first)
    real, calls = federated_build._copy_member, []

    def failing(con, spec, snapshot):
        calls.append(spec.id)
        if len(calls) == 2:
            raise RuntimeError("the store stopped mid-build")
        real(con, spec, snapshot)

    monkeypatch.setattr(federated_build, "_copy_member", failing)
    with pytest.raises(RuntimeError):
        _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v2", [("depot", "city", "new")])),
                                    (_spec("b", "ops"), _member(con, "b", "w2", [("shop", "region", "south")]))])
    assert _federated(con) == {("pg.depot", "city", "old"), ("ops.shop", "region", "north")}


def test_a_column_a_member_newly_classifies_sensitive_leaves_the_federated_copies(con):
    from mnemiq.semantic.values import keyed_by_values, save_with_values

    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'pg.SHOP.ORDERS', 'city', 'Oslo'), ('federated', 'pg.SHOP.ORDERS', 'zone', 'z1')")
    sensitive = Column(id="SHOP.ORDERS.city", object_id="SHOP.ORDERS", name="city", data_type="VARCHAR",
                       pii_level="pii")
    rows = [("SHOP.ORDERS", "zone", "z1")]
    save_with_values(con, keyed_by_values(Snapshot(version="v1", source_id="a", created_at="t", columns=[sensitive]),
                                          rows), rows)
    assert _federated(con) == {("pg.SHOP.ORDERS", "zone", "z1")}

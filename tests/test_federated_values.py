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


def test_a_column_a_member_newly_classifies_sensitive_leaves_only_its_own_federated_copies(con):
    """The save knows the member's catalog in a federation (`enrich` runs one source), so only that member's copies of
    the column go: another member's same-named table and column keep theirs."""
    from mnemiq.semantic.values import keyed_by_values, save_with_values

    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES "
                "('federated', 'pg.SHOP.ORDERS', 'city', 'Oslo'), ('federated', 'pg.SHOP.ORDERS', 'zone', 'z1'), "
                "('federated', 'ops.SHOP.ORDERS', 'city', 'Rome')")
    sensitive = Column(id="SHOP.ORDERS.city", object_id="SHOP.ORDERS", name="city", data_type="VARCHAR",
                       pii_level="pii")
    rows = [("SHOP.ORDERS", "zone", "z1")]
    save_with_values(con, keyed_by_values(Snapshot(version="v1", source_id="a", created_at="t", columns=[sensitive]),
                                          rows), rows, federated_catalog="pg")
    assert _federated(con) == {("pg.SHOP.ORDERS", "zone", "z1"), ("ops.SHOP.ORDERS", "city", "Rome")}


def test_rows_kept_from_an_older_build_lose_a_column_the_member_now_classifies_sensitive(con):
    """The old builder left a column's values under `federated` that the member's snapshot now classifies sensitive;
    keeping the member's rows keeps the rest, never that column."""
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES "
                "('federated', 'pg.depot', 'city', 'Oslo'), ('federated', 'pg.depot', 'zone', 'z1')")
    sensitive = Column(id="depot.city", object_id="depot", name="city", data_type="VARCHAR", pii_level="pii")
    member = Snapshot(version="v2", source_id="a", created_at="t", value_index_digest="d-moved", columns=[sensitive])
    _federate_value_index(con, [(_spec("a", "pg"), member)])
    assert _federated(con) == {("pg.depot", "zone", "z1")}


@pytest.mark.parametrize("order", ["a first", "a.b first"])
def test_an_unchanged_rebuild_keeps_a_value_whose_id_a_nested_catalog_also_spells(con, order):
    """Catalog `a` with object `b.T` and catalog `a.b` spell `a.b.T` alike; `a.b` (empty) owns the id, so it is deleted
    for it, and `a`'s copy, made after every deletion, puts it back."""
    a = (_spec("a", "a"), _member(con, "a", "a1", [("b.T", "code", "x")]))
    ab = (_spec("ab", "a.b"), _member(con, "ab", "ab1", []))
    pairs = [a, ab] if order == "a first" else [ab, a]
    _federate_value_index(con, pairs)
    _federate_value_index(con, pairs)
    assert _federated(con) == {("a.b.T", "code", "x")}


def test_a_generation_the_old_builder_split_keeps_its_federated_rows_and_is_named(con, caplog):
    """The old move skipped ids already starting with the catalog: under catalog `main`, `main.T` stayed with the member
    and `other.T` moved. The member's rows do not make its generation, so the federated rows are kept, not replaced."""
    rows = [("main.T", "code", "m"), ("other.T", "code", "o")]
    digest = value_index_digest(rows)
    write_value_index(con, "a", [("main.T", "code", "m")], generation=digest)
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'main.other.T', 'code', 'o')")
    member = Snapshot(version="v1", source_id="a", created_at="t", value_index_digest=digest)
    with caplog.at_level(logging.WARNING, logger="mnemiq.store.federated_build"):
        _federate_value_index(con, [(_spec("a", "main"), member)])
    assert ("main.other.T", "code", "o") in _federated(con)
    assert any("'a'" in r.getMessage() and "re-enrich" in r.getMessage() for r in caplog.records), caplog.text


def test_a_snapshot_without_a_digest_is_copied_when_nothing_federated_would_be_lost(con):
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES ('a', 'depot', 'city', 'old')")
    member = Snapshot(version="v1", source_id="a", created_at="t")
    _federate_value_index(con, [(_spec("a", "pg"), member)])
    assert _federated(con) == {("pg.depot", "city", "old")}


def test_federated_is_refused_as_a_source_id():
    """The merged copies live under that source: a member of that name would have its own rows taken for copies."""
    with pytest.raises(ValueError, match="federated"):
        _spec("federated", "pg")


def test_a_snapshot_of_the_source_federated_is_refused_by_the_build_before_anything_changes(con):
    rows = [("depot", "city", "Oslo")]
    member = _member(con, "federated", "v1", rows)
    with pytest.raises(ValueError, match="federated"):
        federated_build.build_federated_snapshot(con, [(_spec("a", "pg"), member)], object())
    assert ValueIndex(con, source_id="federated").at(member.value_index_digest).contains("depot", "city", "Oslo")


def _rows(con) -> list[tuple]:
    """Every federated row with its owner, duplicates kept."""
    return sorted(con.execute("SELECT object_id, column_name, value_text, origin_source, origin_object FROM value_index "
                              "WHERE source_id = 'federated'").fetchall(), key=repr)


def test_each_copy_records_its_owner(con):
    _federate_value_index(con, [(_spec("a", "pg"), _member(con, "a", "v1", [("SHOP.ORDERS", "city", "Oslo")]))])
    assert _rows(con) == [("pg.SHOP.ORDERS", "city", "Oslo", "a", "SHOP.ORDERS")]


def test_a_nested_catalog_whose_rows_an_older_build_moved_never_keeps_its_neighbours_withdrawn_value(con):
    """Catalog `a` writes `a.b.T` from its object `b.T`; catalog `a.b` holds no whole generation of its own. Across a
    value change and an unchanged retry, `a`'s copy is replaced by owner: no withdrawn value, no duplicate."""
    ab = (_spec("ab", "a.b"), Snapshot(version="ab1", source_id="ab", created_at="t", value_index_digest="d-moved"))
    _federate_value_index(con, [(_spec("a", "a"), _member(con, "a", "a1", [("b.T", "code", "old")])), ab])
    changed = [(_spec("a", "a"), _member(con, "a", "a2", [("b.T", "code", "new")])), ab]
    _federate_value_index(con, changed)
    _federate_value_index(con, changed)
    assert _rows(con) == [("a.b.T", "code", "new", "a", "b.T")]


@pytest.mark.parametrize("catalog", ["q", None])
def test_a_column_newly_classified_sensitive_leaves_its_copies_after_a_rename_or_a_one_source_enrich(con, catalog):
    """The copies are found by their owner, not by the catalog the save is told (renamed to `q`) or not told (an enrich
    of one source against a store built as a federation)."""
    from mnemiq.semantic.values import keyed_by_values, save_with_values

    _federate_value_index(con, [(_spec("a", "p"), _member(con, "a", "v1", [("T", "city", "Oslo"), ("T", "zone", "z1")]))])
    sensitive = Column(id="T.city", object_id="T", name="city", data_type="VARCHAR", pii_level="pii")
    rows = [("T", "zone", "z1")]
    save_with_values(con, keyed_by_values(Snapshot(version="v2", source_id="a", created_at="t", columns=[sensitive]),
                                          rows), rows, federated_catalog=catalog)
    assert _rows(con) == [("p.T", "zone", "z1", "a", "T")]


def test_a_whole_generation_never_copies_a_column_its_snapshot_classifies_sensitive(con):
    rows = [("T", "city", "Oslo"), ("T", "zone", "z1")]
    member = _member(con, "a", "v1", rows).model_copy(update={"columns": [
        Column(id="T.city", object_id="T", name="city", data_type="VARCHAR", pii_level="pii")]})
    _federate_value_index(con, [(_spec("a", "p"), member)])
    assert _rows(con) == [("p.T", "zone", "z1", "a", "T")]


def test_a_snapshot_without_a_digest_keeps_its_copies_when_both_exist(con, caplog):
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES "
                "('a', 'depot', 'city', 'member'), ('federated', 'pg.depot', 'city', 'copied')")
    with caplog.at_level(logging.WARNING, logger="mnemiq.store.federated_build"):
        _federate_value_index(con, [(_spec("a", "pg"), Snapshot(version="v1", source_id="a", created_at="t"))])
    assert [r[:3] for r in _rows(con)] == [("pg.depot", "city", "copied")]
    assert any("'a'" in r.getMessage() for r in caplog.records), caplog.text


def test_an_ownerless_row_one_member_fits_is_kept_and_stamped_with_it(con):
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'pg.SHOP.T', 'code', 'moved')")
    _federate_value_index(con, [(_spec("a", "pg"), Snapshot(version="v1", source_id="a", created_at="t",
                                                            value_index_digest="d-moved"))])
    assert _rows(con) == [("pg.SHOP.T", "code", "moved", "a", "SHOP.T")]


@pytest.mark.parametrize("inner_whole", [True, False])
def test_an_ownerless_row_several_members_fit_goes_only_when_each_holds_its_whole_generation(con, inner_whole):
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) "
                "VALUES ('federated', 'a.b.T', 'code', 'moved')")
    outer = (_spec("a", "a"), _member(con, "a", "a1", [("b.T", "code", "fresh")]))
    inner = (_spec("ab", "a.b"), _member(con, "ab", "ab1", [("T", "code", "inner")]) if inner_whole else
             Snapshot(version="ab1", source_id="ab", created_at="t", value_index_digest="d-moved"))
    _federate_value_index(con, [outer, inner])
    values = sorted(r[2] for r in _rows(con))
    assert values == (["fresh", "inner"] if inner_whole else ["fresh", "moved"])


@pytest.mark.parametrize("catalog", ["p_g", "p%g"])
def test_a_catalog_is_matched_as_written_never_as_a_pattern(con, catalog):
    """A member whose rows an older build moved keeps what it owns; a row under `pxg`, owned by no member, is deleted:
    read as a pattern, `p_g` or `p%g` would own it and keep it."""
    con.execute("INSERT INTO value_index (source_id, object_id, column_name, value_text) VALUES "
                f"('federated', '{catalog}.depot', 'city', 'kept'), ('federated', 'pxg.depot', 'city', 'orphan')")
    member = Snapshot(version="v1", source_id="u", created_at="t", value_index_digest="d-moved")
    _federate_value_index(con, [(_spec("u", catalog), member)])
    assert _federated(con) == {(f"{catalog}.depot", "city", "kept")}


def test_enrich_in_a_federation_hands_the_save_its_sources_catalog(tmp_path, monkeypatch):
    """The join: `mnemiq enrich` runs one source of a federation, and the save is told that source's catalog, so a column
    it classifies sensitive leaves that source's federated copies and no other's."""
    import json

    import mnemiq.semantic.values as values
    from mnemiq.cli import _cmd_enrich
    from test_value_index_in_the_version import make_depot

    path, settings = make_depot(tmp_path, monkeypatch)
    manifest = tmp_path / "two.json"
    manifest.write_text(json.dumps([
        {"id": "depot", "kind": "sqlite", "target": str(path), "catalog": "dep", "schema": "main"},
        {"id": "other", "kind": "sqlite", "target": str(path), "catalog": "oth", "schema": "main"}]))
    told, real = [], values.save_with_values

    def recording(con, snapshot, rows, **kwargs):
        told.append(kwargs.get("federated_catalog"))
        return real(con, snapshot, rows, **kwargs)

    monkeypatch.setattr(values, "save_with_values", recording)
    assert _cmd_enrich(settings.model_copy(update={"sources_path": str(manifest), "source_id": "other"})) == 0
    assert told == ["oth"], "the catalog of the source enriched, the second in the manifest"
    told.clear()
    assert _cmd_enrich(settings) == 0  # one source: no federation, no catalog
    assert told == [None]

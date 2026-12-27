import os
import signal
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from mnemiq.contract import Column, Example, Snapshot, SourceBinding
from mnemiq.llm.embeddings import EMBED_DIM, FakeEmbedder
from mnemiq.semantic.store import build_example_index, build_index, indexed_version
from mnemiq.store.bootstrap import init_store


class _NoTouchEmbedder:
    """Raises if its network-shaped surface is touched at all -- proves a caller checked for
    empty input before reading `dim` or calling `embed`, the two calls a real LLMEmbedder turns
    into an endpoint round trip (dim itself embeds a one-word probe)."""

    @property
    def dim(self) -> int:
        raise AssertionError("embedder.dim must not be read for empty input")

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("embed() must not be called for empty input")


def _snapshot(version="v1") -> Snapshot:
    return Snapshot(
        version=version,
        source_id="acme",
        created_at="2026-07-13T00:00:00Z",
        source_bindings=[
            SourceBinding(
                id=f"sb:{t}", source_id="acme", object_id=t, source_object=t, binding_type="table"
            )
            for t in ("claim", "person")
        ],
        columns=[
            Column(id="claim.status", object_id="claim", name="status", data_type="text"),
            Column(id="person.age", object_id="person", name="age", data_type="integer"),
        ],
    )


def test_build_index_writes_a_card_per_table(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    assert build_index(con, _snapshot(), FakeEmbedder()) == 2

    rows = con.execute(
        "SELECT object_id, version, len(embedding) FROM semantic_object ORDER BY object_id"
    ).fetchall()
    assert [r[0] for r in rows] == ["claim", "person"]
    assert all(r[1] == "v1" for r in rows)
    assert all(r[2] == EMBED_DIM for r in rows)
    assert indexed_version(con, "acme") == "v1"


def test_rebuilding_the_same_version_is_idempotent(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _snapshot(), FakeEmbedder())
    build_index(con, _snapshot(), FakeEmbedder())
    assert con.execute("SELECT count(*) FROM semantic_object").fetchone()[0] == 2


def test_a_new_version_replaces_the_old_one(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _snapshot("v1"), FakeEmbedder())
    build_index(con, _snapshot("v2"), FakeEmbedder())

    versions = con.execute("SELECT DISTINCT version FROM semantic_object").fetchall()
    assert versions == [("v2",)]  # one live index per source; stale cards never linger
    assert indexed_version(con, "acme") == "v2"


def test_an_index_is_built_at_the_embedder_s_width_not_1536(tmp_path):
    # A local embedding model is rarely 1536 wide (BGE-M3 is 1024, nomic-embed 768). The DDL
    # used to bake EMBED_DIM in at import time while every query cast to the real vector
    # length, so a narrower embedder wrote into a column it could not be compared against.
    con = init_store(str(tmp_path / "s.duckdb"))
    n = build_index(con, _snapshot(), FakeEmbedder(dim=64))

    assert n == 2  # same count the other tests assert
    (decl,) = con.execute(
        "SELECT data_type FROM information_schema.columns "
        "WHERE table_name = 'semantic_object' AND column_name = 'embedding'"
    ).fetchone()
    assert "64" in decl and "1536" not in decl


def test_the_example_index_is_also_built_at_the_embedder_s_width(tmp_path):
    # example has its own DDL, sized independently of semantic_object -- a fix that only
    # touched one of the two would leave this table still fixed at 1536.
    con = init_store(str(tmp_path / "s.duckdb"))
    snap = _snapshot().model_copy(update={"examples": [
        Example(question="how many claims?", sql="SELECT count(*) FROM claim",
                tables=["claim"], object_id="claim"),
    ]})
    n = build_example_index(con, snap, FakeEmbedder(dim=64))

    assert n == 1
    (decl,) = con.execute(
        "SELECT data_type FROM information_schema.columns "
        "WHERE table_name = 'example' AND column_name = 'embedding'"
    ).fetchone()
    assert "64" in decl and "1536" not in decl


def test_a_width_mismatch_against_an_existing_store_is_refused_not_wiped(tmp_path):
    # CREATE TABLE IF NOT EXISTS no-ops against a store already built at a different width, so
    # without the check DuckDB's own ConversionException kills the INSERT on the width mismatch,
    # naming no remedy. Refused before anything is embedded or written.
    path = str(tmp_path / "s.duckdb")
    con = init_store(path)
    build_index(con, _snapshot(), FakeEmbedder())  # 1536-wide, the hosted default
    con.close()

    con = init_store(path)
    with pytest.raises(RuntimeError) as exc_info:
        build_index(con, _snapshot(), FakeEmbedder(dim=1024))
    message = str(exc_info.value)
    assert "1536" in message and "1024" in message

    # The point of the fix: the original build's rows must survive the refused rebuild.
    rows = con.execute("SELECT count(*) FROM semantic_object").fetchone()[0]
    assert rows == 2


def test_an_example_index_width_mismatch_is_also_refused_not_wiped(tmp_path):
    # example has its own DDL and its own DELETE, sized and guarded independently of
    # semantic_object -- a fix that only touched one of the two would leave this table exposed.
    path = str(tmp_path / "s.duckdb")
    snap = _snapshot().model_copy(update={"examples": [
        Example(question="how many claims?", sql="SELECT count(*) FROM claim",
                tables=["claim"], object_id="claim"),
    ]})
    con = init_store(path)
    build_example_index(con, snap, FakeEmbedder())
    con.close()

    con = init_store(path)
    with pytest.raises(RuntimeError) as exc_info:
        build_example_index(con, snap, FakeEmbedder(dim=1024))
    message = str(exc_info.value)
    assert "1536" in message and "1024" in message
    assert con.execute("SELECT count(*) FROM example").fetchone()[0] == 1


def test_build_index_skips_the_embedder_but_still_clears_stale_rows_for_an_empty_snapshot(
    tmp_path,
):
    # Checking for empty input ahead of embedder.dim must not skip the clearing DELETE, which
    # needs no width: a stale card is worse than a missing one, and _NoTouchEmbedder proves the
    # network-shaped surface is untouched at the same time the row count proves nothing stale
    # survives.
    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _snapshot(), FakeEmbedder())
    assert con.execute("SELECT count(*) FROM semantic_object").fetchone()[0] == 2

    empty = Snapshot(version="v2", source_id="acme", created_at="2026-07-13T00:00:00Z")
    assert build_index(con, empty, _NoTouchEmbedder()) == 0
    assert con.execute("SELECT count(*) FROM semantic_object").fetchone()[0] == 0
    assert indexed_version(con, "acme") is None


def test_build_example_index_skips_the_embedder_but_still_clears_stale_rows_with_no_examples(
    tmp_path,
):
    con = init_store(str(tmp_path / "s.duckdb"))
    snap = _snapshot().model_copy(update={"examples": [
        Example(question="how many claims?", sql="SELECT count(*) FROM claim",
                tables=["claim"], object_id="claim"),
    ]})
    build_example_index(con, snap, FakeEmbedder())
    assert con.execute("SELECT count(*) FROM example").fetchone()[0] == 1

    assert build_example_index(con, _snapshot(), _NoTouchEmbedder()) == 0
    assert con.execute("SELECT count(*) FROM example").fetchone()[0] == 0


def test_indexed_version_on_a_never_built_store_returns_none(tmp_path):
    # Exercises the except-duckdb.CatalogException branch: no build_index call has ever run
    # against this connection, so the table itself doesn't exist yet.
    con = init_store(str(tmp_path / "s.duckdb"))
    assert indexed_version(con, "acme") is None


def test_the_full_text_index_is_queryable(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _snapshot(), FakeEmbedder())

    hit = con.execute(
        "SELECT object_id FROM ("
        "  SELECT object_id, fts_main_semantic_object.match_bm25(object_id, 'status') AS score"
        "  FROM semantic_object"
        ") WHERE score IS NOT NULL"
    ).fetchall()
    assert hit == [("claim",)]


class _EndpointDown(FakeEmbedder):
    """Knows its width, then fails: the endpoint answers the probe and drops out mid-build."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding endpoint timed out")


class _LastVectorShort(FakeEmbedder):
    """Every vector but the last is well formed, so the build fails while it is writing its rows."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = super().embed(texts)
        return [*vectors[:-1], vectors[-1][:-1]]


def _with_examples(version="v1", *questions):
    return _snapshot(version).model_copy(update={"examples": [
        Example(question=q, sql="SELECT count(*) FROM claim", tables=["claim"], object_id="claim") for q in questions]})


def _searched(con, word):
    return [r[0] for r in con.execute(
        "SELECT object_id FROM (SELECT object_id, fts_main_semantic_object.match_bm25(object_id, ?) AS score "
        "FROM semantic_object) WHERE score IS NOT NULL", [word]).fetchall()]


@pytest.mark.parametrize("embedder", [_EndpointDown(), _LastVectorShort()], ids=["embedding", "writing"])
def test_a_rebuild_that_fails_keeps_the_live_cards_and_their_search(tmp_path, embedder):
    path = str(tmp_path / "s.duckdb")
    con = init_store(path)
    build_index(con, _snapshot("v1"), FakeEmbedder())
    before = con.execute("SELECT * FROM semantic_object ORDER BY object_id").fetchall()

    with pytest.raises((RuntimeError, duckdb.Error)):
        build_index(con, _snapshot("v2"), embedder)
    con.close()

    con = init_store(path)  # as the next process finds it
    assert con.execute("SELECT * FROM semantic_object ORDER BY object_id").fetchall() == before
    assert indexed_version(con, "acme") == "v1" and _searched(con, "status") == ["claim"]
    assert con.execute("SELECT count(*) FROM duckdb_indexes() WHERE index_name = 'semantic_object_hnsw'").fetchone()[0] == 1


def _sized(version, tables):
    return Snapshot(version=version, source_id="acme", created_at="t", columns=[
        Column(id=f"t{i}.id", object_id=f"t{i}", name="id") for i in range(tables)])


def _nearest(con, dim, limit=10):
    """The cards the vector index finds, by a query its plan shows it answers."""
    query = (f"SELECT object_id FROM semantic_object ORDER BY array_cosine_distance(embedding, "
             f"{FakeEmbedder(dim=dim).embed(['a card'])[0]}::FLOAT[{dim}]) LIMIT {limit}")
    assert "HNSW_INDEX_SCAN" in con.execute("EXPLAIN " + query).fetchall()[0][1]
    return {r[0] for r in con.execute(query).fetchall()}


def test_the_vector_index_finds_every_card_of_a_smaller_rebuild(tmp_path):
    # Built over rows its own transaction deleted, the index spends its answers on them and finds none of the live ones.
    path = str(tmp_path / "s.duckdb")
    con = init_store(path)
    build_index(con, _sized("v1", 400), FakeEmbedder(dim=32))
    build_index(con, _sized("v2", 2), FakeEmbedder(dim=32))
    assert _nearest(con, 32) == {"t0", "t1"}
    con.close()
    assert _nearest(init_store(path), 32) == {"t0", "t1"}


def test_a_rebuild_keeps_another_sources_cards_and_an_empty_one_leaves_none_in_the_search_indexes(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _sized("v1", 3), FakeEmbedder(dim=32))
    other = Snapshot(version="o1", source_id="other", created_at="t", columns=[
        Column(id="ledger.id", object_id="ledger", name="id")])
    build_index(con, other, FakeEmbedder(dim=32))
    assert _nearest(con, 32) == {"t0", "t1", "t2", "ledger"} == set(_searched(con, "unknown"))
    con.execute("UPDATE semantic_object SET source_id = NULL WHERE source_id = 'other'")  # no source is another one too

    build_index(con, Snapshot(version="v2", source_id="acme", created_at="t"), _NoTouchEmbedder())
    assert _nearest(con, 32) == {"ledger"}
    assert con.execute("SELECT name FROM fts_main_semantic_object.docs").fetchall() == [("ledger",)]


def _holding(version, prefix, tables, question):
    return Snapshot(version=version, source_id="acme", created_at="t", columns=[
        Column(id=f"{prefix}{i}.id", object_id=f"{prefix}{i}", name=f"{prefix}_id") for i in range(tables)],
        examples=[Example(question=question, sql="SELECT 1", tables=[f"{prefix}0"], object_id=f"{prefix}0")])


@pytest.mark.parametrize("when, version, prefix, tables, question", [
    ("before", "v1", "walrus", 20, "how many walruses?"), ("after", "v2", "giraffe", 2, "how many giraffes?")])
def test_a_build_killed_at_its_commit_leaves_one_whole_index_on_disk(tmp_path, when, version, prefix, tables, question):
    # Killed, not interrupted: no handler runs, and the next process opens whatever reached the disk.
    from mnemiq.semantic.store import build_indexes

    path = str(tmp_path / "s.duckdb")
    con = init_store(path)
    build_indexes(con, _holding("v1", "walrus", 20, "how many walruses?"), FakeEmbedder(dim=32))
    con.close()
    script = f"""
import os, signal
from mnemiq.llm.embeddings import FakeEmbedder
from mnemiq.semantic.store import build_indexes
from mnemiq.store.bootstrap import init_store
from tests.test_semantic_store import _holding

class Killed:
    def __init__(self, con):
        self._con = con
    def execute(self, sql, *args):
        if sql == "COMMIT" and {when!r} == "after":
            self._con.execute(sql)
        if sql == "COMMIT":
            os.kill(os.getpid(), signal.SIGKILL)
        return self._con.execute(sql, *args)
    def __getattr__(self, name):
        return getattr(self._con, name)

build_indexes(Killed(init_store({path!r})), _holding("v2", "giraffe", 2, "how many giraffes?"), FakeEmbedder(dim=32))
"""
    killed = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parent.parent, capture_output=True,
                            text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])})
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    if when == "after":
        assert Path(path + ".wal").stat().st_size > 0  # the commit is in the log alone, so opening the store replays it

    con = init_store(path)
    whole = sorted(f"{prefix}{i}" for i in range(tables))  # lists, so a card recovered twice is seen
    assert indexed_version(con, "acme") == version
    assert sorted(r[0] for r in con.execute("SELECT object_id FROM semantic_object").fetchall()) == whole
    assert sorted(r[0] for r in con.execute("SELECT name FROM fts_main_semantic_object.docs").fetchall()) == whole
    assert sorted(_searched(con, f"{prefix}_id")) == whole
    assert _nearest(con, 32, limit=50) == set(whole)
    assert con.execute("SELECT question FROM example").fetchall() == [(question,)]


@pytest.mark.parametrize("at", ["BEGIN", "create_fts_index", "COMMIT"])
def test_a_rebuild_interrupted_between_statements_keeps_the_live_cards(tmp_path, at):
    # Ctrl-C as the transaction has begun, once the new rows are in, or before they are committed. No statement failed,
    # so DuckDB cancels nothing itself.
    class Interrupted:
        def __init__(self, con):
            self._con = con

        def execute(self, sql, *args):
            if at in sql:
                if at == "BEGIN":
                    self._con.execute(sql, *args)
                raise KeyboardInterrupt
            return self._con.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._con, name)

    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _snapshot("v1"), FakeEmbedder())
    with pytest.raises(KeyboardInterrupt):
        build_index(Interrupted(con), _snapshot("v2"), FakeEmbedder())
    assert indexed_version(con, "acme") == "v1" and _searched(con, "status") == ["claim"]
    assert build_index(con, _snapshot("v2"), FakeEmbedder()) == 2  # no transaction left open behind it


@pytest.mark.parametrize("embedder", [_EndpointDown(), _LastVectorShort()], ids=["embedding", "writing"])
def test_an_example_rebuild_that_fails_keeps_the_live_examples(tmp_path, embedder):
    con = init_store(str(tmp_path / "s.duckdb"))
    build_example_index(con, _with_examples("v1", "how many claims?"), FakeEmbedder())
    with pytest.raises((RuntimeError, duckdb.Error)):
        build_example_index(con, _with_examples("v2", "claims by status?", "open claims?"), embedder)
    assert con.execute("SELECT question FROM example").fetchall() == [("how many claims?",)]


def test_a_first_build_that_fails_leaves_no_table_for_the_next_to_trip_on(tmp_path):
    # A table left empty would still hold its width, and refuse an embedder of any other.
    con = init_store(str(tmp_path / "s.duckdb"))
    for embedder in (_EndpointDown(), _LastVectorShort()):
        with pytest.raises((RuntimeError, duckdb.Error)):
            build_index(con, _snapshot(), embedder)
    assert build_index(con, _snapshot(), FakeEmbedder(dim=64)) == 2


def test_an_empty_first_build_makes_no_table_whose_width_is_a_guess(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    assert build_index(con, Snapshot(version="v1", source_id="acme", created_at="t"), _NoTouchEmbedder()) == 0
    assert build_index(con, _snapshot("v2"), FakeEmbedder(dim=64)) == 2


def test_both_indexes_are_replaced_together_or_not_at_all(tmp_path):
    from mnemiq.semantic.store import build_indexes

    class ExamplesFail(FakeEmbedder):
        def embed(self, texts):
            if any("?" in t for t in texts):  # a question: the cards are embedded, the examples are not
                raise RuntimeError("embedding endpoint timed out")
            return super().embed(texts)

    con = init_store(str(tmp_path / "s.duckdb"))
    assert build_indexes(con, _with_examples("v1", "how many claims?"), FakeEmbedder()) == (2, 1)
    with pytest.raises(RuntimeError):
        build_indexes(con, _with_examples("v2", "claims by status?"), ExamplesFail())
    assert indexed_version(con, "acme") == "v1"
    assert con.execute("SELECT question FROM example").fetchall() == [("how many claims?",)]


def test_a_build_that_fails_writing_its_examples_keeps_the_last_cards_too(tmp_path):
    from mnemiq.semantic.store import build_indexes

    class ShortQuestions(FakeEmbedder):
        def embed(self, texts):  # the cards are written whole, and the examples' insert is refused
            return [v[:-1] if "?" in t else v for t, v in zip(texts, super().embed(texts), strict=True)]

    con = init_store(str(tmp_path / "s.duckdb"))
    build_indexes(con, _with_examples("v1", "how many claims?"), FakeEmbedder())
    with pytest.raises(duckdb.Error):
        build_indexes(con, _with_examples("v2", "claims by status?"), ShortQuestions())
    assert indexed_version(con, "acme") == "v1" and _searched(con, "status") == ["claim"]
    assert con.execute("SELECT question FROM example").fetchall() == [("how many claims?",)]


def test_a_commit_that_fails_raises_its_own_cause(tmp_path):
    # DuckDB ends the transaction itself when a commit fails, so rolling back would raise in place of the cause.
    from mnemiq.semantic.store import _one_transaction

    con = init_store(str(tmp_path / "s.duckdb"))
    con.execute("CREATE TABLE t (k INTEGER PRIMARY KEY)")
    with pytest.raises(duckdb.Error, match="constraint"):
        with _one_transaction(con):
            con.execute("INSERT INTO t VALUES (1)")
            con.cursor().execute("INSERT INTO t VALUES (1)")  # another connection takes the key first
    assert con.execute("SELECT count(*) FROM t").fetchone() == (1,)

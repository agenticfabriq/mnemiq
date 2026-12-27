import pytest

import mnemiq.cli as cli
from mnemiq.config import Settings


def test_build_does_not_publish_without_control_dsn(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("mnemiq.store.control.publish_version",
                        lambda *a, **k: calls.append(a))
    s = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, pg_dsn=None,
                 acme_data_dir=None, source_id="acme", store_path=str(tmp_path / "s.duckdb"),
                 control_dsn=None)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: s))
    # The build may fail for unrelated reasons (no LLM creds in the test env); the invariant we
    # assert is only that publish is never called when control_dsn is None.
    try:
        cli.main(["build"])
    except Exception:
        pass
    assert calls == []


def test_a_build_that_fails_leaves_the_store_serving_its_last_one(monkeypatch, tmp_path):
    from mnemiq.contract import Column, Example, Snapshot
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.semantic.store import indexed_version
    from mnemiq.store.bootstrap import init_store
    from mnemiq.store.snapshot_store import save_snapshot

    class ExamplesFail(FakeEmbedder):
        def embed(self, texts):
            if any("?" in t for t in texts):  # the cards are embedded, the examples are not
                raise RuntimeError("embedding endpoint timed out")
            return super().embed(texts)

    def save(version, question):
        con = init_store(path)
        save_snapshot(con, Snapshot(
            version=version, source_id="acme", created_at="t", columns=[Column(id="claim.id", object_id="claim", name="id")],
            examples=[Example(question=question, sql="SELECT count(*) FROM claim", tables=["claim"], object_id="claim")]))
        con.close()

    path = str(tmp_path / "s.duckdb")
    s = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, pg_dsn=None, acme_data_dir=None, source_id="acme",
                 store_path=path, control_dsn=None)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: s))
    monkeypatch.setattr("mnemiq.llm.embeddings.LLMEmbedder", lambda settings: FakeEmbedder())
    save("v1", "how many claims?")
    assert cli.main(["build"]) == 0

    save("v2", "claims by status?")
    monkeypatch.setattr("mnemiq.llm.embeddings.LLMEmbedder", lambda settings: ExamplesFail())
    with pytest.raises(RuntimeError, match="timed out"):
        cli.main(["build"])
    con = init_store(path)
    assert indexed_version(con, "acme") == "v1"
    assert con.execute("SELECT question FROM example").fetchall() == [("how many claims?",)]

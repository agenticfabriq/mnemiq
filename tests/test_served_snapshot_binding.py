"""What retrieval serves is bound to the snapshot the runtime serves, not to the index the store last built (M392).

The store keeps one card index and one example index, which `mnemiq build` replaces. Between `mnemiq enrich` and
`mnemiq build`, and in direct mode from `build` until a restart (a running server never reloads), the served snapshot is
read with another snapshot's index. Cards were already re-rendered from the served snapshot (M274); the packet was still
stamped with the index's version, which keys the result cache and the trace, and an example the served snapshot
withdrew was still retrieved.
"""
from __future__ import annotations

import logging

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, IdentityContext, Snapshot, SourceBinding
from mnemiq.contract.semantic import Example
from mnemiq.llm.embeddings import FakeEmbedder
from mnemiq.semantic.retrieval import retrieve
from mnemiq.semantic.store import build_example_index, build_index
from mnemiq.store.bootstrap import init_store

_IDENTITY = IdentityContext(tenant_id="t1", principal_id="u1", roles=["analyst"])
_ASKED = Example(question="how many claims are open?", sql="SELECT count(*) FROM claim WHERE status = 'open'",
                 tables=["claim"], object_id="claim")
_OTHER = Example(question="list the claims", sql="SELECT claim_identifier FROM claim", tables=["claim"],
                 object_id="claim")


class _Authz:
    def grants_for(self, identity):
        return GrantSet(frozenset({"claim", "policy"}))


def _snapshot(version: str, examples=()) -> Snapshot:
    tables = {"claim": "claim_identifier", "policy": "policy_identifier"}
    return Snapshot(
        version=version, source_id="acme", created_at="2026-12-16T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="acme", object_id=t, source_object=t,
                                       binding_type="table") for t in tables],
        columns=[Column(id=f"{t}.{c}", object_id=t, name=c, data_type="text") for t, c in tables.items()],
        examples=list(examples),
    )


def _store(tmp_path, built: Snapshot):
    con = init_store(str(tmp_path / "store.duckdb"))
    build_index(con, built, FakeEmbedder())
    build_example_index(con, built, FakeEmbedder())
    return con


def _ask(con, served: Snapshot | None, question="how many claims are open?", k=5):
    return retrieve(con, question, _IDENTITY, _Authz(), FakeEmbedder(), k=k, snapshot=served,
                    columns=served.columns if served is not None else (), withheld=None)


def test_the_packet_is_stamped_with_the_served_snapshots_version(tmp_path):
    con = _store(tmp_path, _snapshot("v1"))
    packet = _ask(con, _snapshot("v2"), "claim_identifier")
    assert packet.cards and packet.enrichment_version == "v2"


def test_without_a_snapshot_the_packet_keeps_the_index_version(tmp_path):
    con = _store(tmp_path, _snapshot("v1"))
    packet = _ask(con, None, "claim_identifier")
    assert packet.cards and packet.enrichment_version == "v1"


def test_an_example_the_served_snapshot_withdrew_is_never_retrieved(tmp_path):
    """The withdrawn example matches the question best; the held one takes its place in the cut to `k`."""
    con = _store(tmp_path, _snapshot("v1", [_ASKED, _OTHER]))
    packet = _ask(con, _snapshot("v2", [_OTHER]), k=1)
    assert [e.question for e in packet.examples] == [_OTHER.question]


def test_withdrawn_examples_never_fill_the_cut_and_are_matched_on_their_sql_too(tmp_path):
    """Three withdrawn examples rank ahead of the held one (the same question, SQL that sorts first) and fill the
    `k * 3` the query fetches for k = 1: matched after the fetch, the held one would never be reached; matched on the
    question alone, a withdrawn one would be served for it."""
    held = Example(question=_ASKED.question, sql="SELECT count(*) FROM claim WHERE status = 'open' -- held",
                   tables=["claim"], object_id="claim")
    withdrawn = [Example(question=_ASKED.question, sql=f"SELECT {n} FROM claim", tables=["claim"], object_id="claim")
                 for n in ("1", "2", "3")]
    con = _store(tmp_path, _snapshot("v1", [*withdrawn, held]))
    packet = _ask(con, _snapshot("v2", [held]), k=1)
    assert [(e.question, e.sql) for e in packet.examples] == [(held.question, held.sql)]


def test_a_packet_with_no_card_is_still_stamped_with_the_served_snapshots_version(tmp_path):
    from mnemiq.authz.grants import GrantSet

    class _Nothing:
        def grants_for(self, identity):
            return GrantSet(frozenset())

    class _OnlyNew:
        def grants_for(self, identity):
            return GrantSet(frozenset({"refund"}))

    con = _store(tmp_path, _snapshot("v1"))
    served = _snapshot("v2")
    for authz in (_Nothing(), _OnlyNew()):  # nothing granted; a table the index has not seen
        packet = retrieve(con, "refunds", _IDENTITY, authz, FakeEmbedder(), snapshot=served, columns=served.columns,
                          withheld=None)
        assert packet.cards == [] and packet.enrichment_version == "v2"


def test_an_example_the_served_snapshot_holds_is_retrieved_as_before(tmp_path):
    con = _store(tmp_path, _snapshot("v1", [_ASKED, _OTHER]))
    packet = _ask(con, _snapshot("v1", [_ASKED, _OTHER]), k=1)
    assert [e.question for e in packet.examples] == [_ASKED.question]


def test_an_index_for_another_version_is_said_once(tmp_path, caplog):
    """Once per (index, served) pair in a process, so versions of its own: another test may have said v1 and v2."""
    con = _store(tmp_path, _snapshot("said-index"))
    with caplog.at_level(logging.WARNING, logger="mnemiq.semantic.retrieval"):
        _ask(con, _snapshot("said-served"), "claim_identifier")
        _ask(con, _snapshot("said-served"), "claim_identifier")
    said = [r.getMessage() for r in caplog.records if "said-index" in r.getMessage() and "said-served" in r.getMessage()]
    assert len(said) == 1, said

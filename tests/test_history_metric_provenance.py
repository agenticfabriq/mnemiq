"""A history turn computed from a governed metric carries the metrics it named and the snapshot version that produced
it, and is replayed only while the request's snapshot is that version and still serves every one of those metrics.

Otherwise the turn is dropped whole before the prompt (and in Superset mode before its SQL is run again): a metric
withdrawn, withheld from a replica, or redefined would let an earlier formula steer the new answer. A turn the writer
answered names no metric and is kept as before; one stored without its version cannot be vouched for."""

from __future__ import annotations

from types import SimpleNamespace

from mnemiq.agent.history import vouched_history
from mnemiq.agent.loop import AgentAnswer
from mnemiq.contract.seams import HistoryTurn
from mnemiq.server.serialize import answer_payload
from tests.test_direct_doors_reload import WHO, published  # noqa: F401 (fixture)

WRITER = HistoryTurn(question="how many claims?", sql="SELECT count(*) FROM claim", grant_fingerprint="g")


def _metric_turn(version: str | None = "v2", metrics=("claim_count",)) -> HistoryTurn:
    return HistoryTurn(question="the claim count?", sql="SELECT count(*) AS claim_count FROM claim",
                       metrics=list(metrics), snapshot_version=version, grant_fingerprint="g")


def _snapshot(version: str = "v2", metrics=("claim_count",)):
    return SimpleNamespace(version=version, metrics=[SimpleNamespace(id=m) for m in metrics])


def test_a_turn_the_writer_answered_is_kept_whatever_the_snapshot():
    assert vouched_history([WRITER], _snapshot(version="v9", metrics=())) == [WRITER]


def test_a_metric_turn_is_kept_while_its_snapshot_serves_its_metrics():
    turn = _metric_turn()
    assert vouched_history([turn], _snapshot()) == [turn]


def test_a_metric_turn_from_another_snapshot_version_is_dropped():
    """Redefined or withdrawn, the version moved: the turn's SQL was compiled from what the snapshot held then."""
    assert vouched_history([_metric_turn(version="v1")], _snapshot()) == []


def test_a_metric_turn_whose_metric_this_snapshot_does_not_serve_is_dropped():
    """A replica withholding metrics serves the same version without them."""
    assert vouched_history([_metric_turn()], _snapshot(metrics=())) == []


def test_a_metric_turn_stored_without_its_version_is_dropped():
    assert vouched_history([_metric_turn(version=None)], _snapshot()) == []


def test_the_turns_kept_keep_their_order():
    first, second = _metric_turn(), WRITER
    assert vouched_history([first, _metric_turn(version="v1"), second], _snapshot()) == [first, second]
    assert vouched_history(None, _snapshot()) == []


def _asking(rt, monkeypatch) -> list:
    """Each history the agent is handed, as the request's packet carries it."""
    seen: list = []

    def answer(packet, snapshot, grants, identity, emit=None):
        seen.append(list(packet.history))
        return AgentAnswer(answer="A")

    monkeypatch.setattr(rt.agent, "answer", answer)
    return seen


def test_direct_mode_reminds_a_request_only_of_the_turns_its_snapshot_vouches_for(published, monkeypatch):  # noqa: F811
    rt, first, newer = published
    seen = _asking(rt, monkeypatch)
    fingerprint = rt.authz.grants_for(WHO).fingerprint
    writer = WRITER.model_copy(update={"grant_fingerprint": fingerprint})
    stale = _metric_turn(version="an-earlier-version").model_copy(update={"grant_fingerprint": fingerprint})
    rt.ask("and last month?", WHO, history=[writer, stale])
    assert [turn.question for turn in seen[0]] == [writer.question]


def test_an_answer_records_the_snapshot_it_was_answered_from(published, monkeypatch):  # noqa: F811
    rt, first, newer = published
    _asking(rt, monkeypatch)
    answer = rt.ask("how many claims?", WHO)
    assert answer.snapshot_version == rt._installed[0].version
    assert answer_payload(answer)["snapshot_version"] == answer.snapshot_version


def test_mcp_answers_carry_the_snapshot_version_too():
    from mnemiq.mcp.server import _db_read

    answer = AgentAnswer(answer="A")
    answer.snapshot_version = "v-7"
    asked = SimpleNamespace(ask=lambda question, identity, mode=None, profile=None: answer)
    assert _db_read(asked, WHO, "how many claims?")["snapshot_version"] == "v-7"

"""Cards fitted to the model's window once every column is described (M127).

Describing every column (M112) took a design partner's largest prompt to 40,293 tokens against a
28,672-token window, and every question reaching their wide tables was refused. These pin what
the fit promises: nothing changes while a prompt fits; past the window every column keeps its name
and type, and descriptions go first to the columns the question names; and both doors -- the
product's `Runtime.ask` and the eval's `build_engine` -- fit the same way.
"""

from __future__ import annotations

import logging
import math
import unicodedata
from dataclasses import replace

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.config import Settings
from mnemiq.contract import Column, Definition, JoinKey, Relationship, Snapshot, SourceBinding
from mnemiq.generate.prompts import user_prompt
from mnemiq.llm import window
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.fit import FEEDBACK_ALLOWANCE, PromptFitter, rank_columns
from mnemiq.semantic.retrieval import ContextPacket, RetrievedCard
from mnemiq.sql.policy import build_access_policy

REPLY = 4000


def _snapshot(width: int = 60) -> Snapshot:
    """A wide table and a narrow one, every column described at length, joined on lot_id."""
    tables = {"wide_trace": width, "lot": 3}
    columns = []
    for table, n in tables.items():
        names = ["lot_id", "body_weight", "grade_code"] + [f"step_{i:03d}_time" for i in range(n - 3)]
        for name in names[:n]:
            columns.append(Column(id=f"{table}.{name}", object_id=table, name=name, data_type="text",
                                  description=f"The {name.replace('_', ' ')} recorded for each lot "
                                              f"in {table}, kept as written by the line system."))
    return Snapshot(
        version="v1", source_id="s", created_at="2026-10-03T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="s", object_id=t, source_object=t,
                                       binding_type="table") for t in tables],
        columns=columns,
        relationships=[Relationship(**{"id": "r1", "from": "wide_trace", "to": "lot",
                                       "cardinality": "many_to_one",
                                       "join_keys": [JoinKey(left="lot_id", right="lot_id")]})],
        definitions=[Definition(id="d1", term="defect", domain="plant",
                                definition="A wafer is defective when GRADE_CODE is not A00.",
                                bound_objects=["wide_trace"])],
    )


def _grants(snap: Snapshot) -> GrantSet:
    return window.everything(snap)


def _packet(snap: Snapshot, question: str = "total body weight per lot") -> ContextPacket:
    grants = _grants(snap)
    cards = build_cards(snap, policy=build_access_policy(snap, grants))
    return ContextPacket(question=question, grant_fingerprint="fp", enrichment_version=None,
                         cards=[RetrievedCard(object_id=c.object_id, card=c.text, score=1.0)
                                for c in cards],
                         definitions=list(snap.definitions), withheld=None)


def _fitter(window_tokens: int | None, count=None) -> PromptFitter:
    return PromptFitter(dialect="duckdb", card_style="cards", reply_tokens=REPLY,
                        window=window_tokens, count=count)


def _tokens(fitter: PromptFitter, packet: ContextPacket) -> int:
    """A quarter of the characters: the counting server these tests stand in for."""
    return (len(fitter.system()) + len(user_prompt(packet))) // 4


# --- the renderer -------------------------------------------------------------------------------

def test_describe_withholds_only_the_description():
    snap = _snapshot(5)
    full = {c.object_id: c.text for c in build_cards(snap)}
    bare = {c.object_id: c.text for c in build_cards(snap, describe=lambda t, c: False)}
    for column in snap.columns:
        assert f"- {column.name} (text)" in bare[column.object_id], "name and type stay"
        assert column.description not in bare[column.object_id]
        assert column.description in full[column.object_id]
    assert {c.object_id: c.text for c in build_cards(snap, describe=None)} == full


# --- nothing changes while it fits --------------------------------------------------------------

def test_a_prompt_that_fits_comes_back_as_the_same_packet_asking_the_server_once_at_most():
    """The first question asks once, to learn the server's window (it outranks a declared one); a
    server that gave none is not asked again, and a prompt whose bytes fit needs no count."""
    snap = _snapshot()
    packet = _packet(snap)
    asked = []
    fitter = _fitter(10_000_000, count=lambda s, u: asked.append(1))
    assert fitter.fit(packet, snap, _grants(snap)) is packet
    assert fitter.fit(_packet(snap, "another"), snap, _grants(snap)).descriptions is None
    assert asked == [1]

    known = []
    fitter = _fitter(None, count=lambda s, u: known.append(1) or (len(s + u) // 4, 10_000_000))
    fitter.fit(packet, snap, _grants(snap))
    assert fitter.fit(_packet(snap, "another"), snap, _grants(snap)).descriptions is None
    assert known == [1], "once the window is known, bytes that fit need no request"


def test_the_server_count_decides_when_the_estimate_is_over():
    """Bytes overcount English (the window sits between characters / 2.5 and the bytes); the
    server's count is the real one."""
    snap = _snapshot()
    packet = _packet(snap)
    fitter = _fitter(None)
    chars = len(fitter.system()) + len(user_prompt(packet))
    window_tokens = math.ceil(chars / 2.5) + REPLY + FEEDBACK_ALLOWANCE - 1  # the estimate misses
    fitter = _fitter(window_tokens, count=lambda s, u: (len(s + u) // 4, window_tokens))
    assert fitter.fit(packet, snap, _grants(snap)) is packet


def test_without_a_known_window_nothing_changes():
    snap = _snapshot()
    packet = _packet(snap)
    assert _fitter(None, count=lambda s, u: None).fit(packet, snap, _grants(snap)) is packet


def test_a_failing_count_or_fit_never_stops_a_question(caplog):
    snap = _snapshot()
    packet = _packet(snap)

    def boom(system, user):
        raise RuntimeError("tokenize exploded")

    with caplog.at_level(logging.WARNING):
        assert _fitter(1_000, count=boom).fit(packet, snap, _grants(snap)) is packet
    assert "sending them as retrieved" in caplog.text


# --- past the window ----------------------------------------------------------------------------

def test_past_the_window_every_column_keeps_its_name_and_the_prompt_fits():
    snap = _snapshot()
    packet = _packet(snap)
    probe = _fitter(None)
    full = _tokens(probe, packet)
    window_tokens = full + REPLY + FEEDBACK_ALLOWANCE - full // 3  # a third too small
    fitter = _fitter(window_tokens, count=lambda s, u: (len(s + u) // 4, window_tokens))

    fitted = fitter.fit(packet, snap, _grants(snap))

    assert fitted is not packet
    sent, described = fitted.descriptions
    assert 0 < sent < described == len(snap.columns)
    text = "\n".join(c.card for c in fitted.cards)
    assert all(f"- {c.name} (text)" in text for c in snap.columns), "no column became unfindable"
    assert _tokens(fitter, fitted) + REPLY + FEEDBACK_ALLOWANCE <= window_tokens


def test_the_columns_the_question_and_definitions_name_keep_their_descriptions():
    snap = _snapshot()
    packet = _packet(snap, question="total BODY_WEIGHT per lot")
    probe = _fitter(None)
    bare = replace(packet, cards=[RetrievedCard(object_id=c.object_id, card=c.text, score=1.0)
                                  for c in build_cards(snap, describe=lambda t, c: False)])
    one = len(snap.columns[0].description) // 4  # a description's tokens, at the server's rate
    # The descriptionless floor plus room for about six descriptions, with the fit's margin.
    window_tokens = math.ceil((_tokens(probe, bare) + 6 * one) * 1.05) + REPLY + FEEDBACK_ALLOWANCE
    fitter = _fitter(window_tokens, count=lambda s, u: (len(s + u) // 4, window_tokens))

    fitted = fitter.fit(packet, snap, _grants(snap))
    wide = next(c.card for c in fitted.cards if c.object_id == "wide_trace")
    described = {c.name for c in snap.columns
                 if c.object_id == "wide_trace" and c.description in wide}
    assert {"body_weight", "grade_code"} <= described, "named by the question and a definition"
    assert len(described) < 20


def test_the_ranking_is_named_then_join_keys_then_shared_words():
    snap = _snapshot(8)
    packet = _packet(snap, question="when did step 004 happen for BODY_WEIGHT")
    ranked = rank_columns(packet, snap, build_access_policy(snap, _grants(snap)))
    position = {key: i for i, key in enumerate(ranked)}
    named = [("wide_trace", "body_weight"), ("wide_trace", "grade_code")]  # question, definition
    joins = [("wide_trace", "lot_id"), ("lot", "lot_id")]
    worded = ("wide_trace", "step_004_time")  # "step" and "004" are question words
    assert max(position[k] for k in named) < min(position[k] for k in joins)
    assert max(position[k] for k in joins) < position[worded]
    assert position[worded] < position[("wide_trace", "step_000_time")]


def test_a_window_too_small_for_names_alone_sends_none_and_says_so(caplog):
    snap = _snapshot()
    packet = _packet(snap)
    fitter = _fitter(REPLY + FEEDBACK_ALLOWANCE + 10,
                     count=lambda s, u: (len(s + u) // 4, REPLY + FEEDBACK_ALLOWANCE + 10))
    with caplog.at_level(logging.WARNING):
        fitted = fitter.fit(packet, snap, _grants(snap))
    assert fitted.descriptions == (0, len(snap.columns))
    assert "even with no column descriptions" in caplog.text


# --- both doors ---------------------------------------------------------------------------------

def test_both_doors_fit_the_packet_before_the_agent_sees_it():
    """The two-doors scan, for the fit: an eval that skipped it would measure prompts `ask` no
    longer sends, and the reverse would leave the product refusing what the eval answered."""
    import ast
    import inspect
    import textwrap

    import mnemiq.runtime as runtime_module
    from mnemiq.eval.engine import build_engine

    def fits_before_answer(function) -> bool:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)]
        fit = [n.lineno for n in calls if n.func.attr == "fit"]
        answer = [n.lineno for n in calls if n.func.attr == "answer"]
        return bool(fit) and bool(answer) and min(fit) < min(answer)

    assert fits_before_answer(runtime_module.Runtime.ask)
    assert fits_before_answer(build_engine)


def test_runtime_ask_hands_the_agent_the_fitted_packet(monkeypatch, tmp_path):
    """The join, not the ends: the product door with a real fitter and a window too small."""
    import mnemiq.runtime as rt_mod
    from mnemiq.agent.loop import AgentAnswer
    from mnemiq.runtime import Runtime

    snap = _snapshot()
    packet = _packet(snap)
    probe = _fitter(None)
    full = _tokens(probe, packet)
    window_tokens = full + REPLY + FEEDBACK_ALLOWANCE - full // 3
    seen = {}

    class _Agent:
        def decline_if_too_long(self, question):  # the doors ask before retrieval (M147)
            return None

        def answer(self, packet, snapshot, grants, identity, emit=None):
            seen["packet"] = packet
            return AgentAnswer(answer="A")

    class _Authz:
        def grants_for(self, identity):
            return _grants(snap)

    monkeypatch.setattr(rt_mod, "retrieve", lambda *a, **k: packet)
    settings = Settings(llm_base_url=None, llm_api_key=None, llm_model=None, pg_dsn="x",
                        acme_data_dir=None, store_path=str(tmp_path / "s.duckdb"))
    from mnemiq.contract import IdentityContext

    rt = Runtime(con=duckdb.connect(), snapshot=snap, adapter=None, agent=_Agent(), embedder=None,
                 authz=_Authz(), settings=settings,
                 fitter=_fitter(window_tokens,
                                count=lambda s, u: (len(s + u) // 4, window_tokens)))
    rt.ask("total body weight per lot", IdentityContext(tenant_id="t", principal_id="p", roles=[]))

    assert seen["packet"] is not packet and seen["packet"].descriptions is not None


# --- the boot advisory --------------------------------------------------------------------------

def _counting_server(window_tokens: int):
    import json

    import httpx

    def handle(request):
        body = json.loads(request.content)["messages"]
        return httpx.Response(200, json={"count": (len(body[0]["content"]) + len(body[1]["content"])) // 4,
                                         "max_model_len": window_tokens})
    return httpx.Client(transport=httpx.MockTransport(handle))


class _All:
    def __init__(self, snap):
        self._snap = snap

    def grants_for(self, identity):
        return window.everything(self._snap)


@pytest.mark.parametrize("room", ["fits", "trims", "too small", "inside the allowance"])
def test_the_advisory_says_whether_the_window_fits_trims_or_is_too_small(caplog, room):
    from mnemiq.runtime import _warn_prompt_window

    snap = _snapshot()
    settings = Settings(llm_base_url="http://127.0.0.1:9/v1", llm_api_key="k", llm_model="m",
                        retrieval_k=2)
    con = duckdb.connect()
    full = window.worst_window(con, snap, settings, "duckdb", _All(snap),
                               http=_counting_server(10**9))
    floor = window.worst_window(con, snap, settings, "duckdb", _All(snap),
                                http=_counting_server(1))  # forces the floor measurement
    window_tokens = {"fits": full.needed,
                     "trims": floor.floor_tokens + REPLY + FEEDBACK_ALLOWANCE,
                     "too small": floor.floor_tokens + REPLY - 1,
                     # the fit keeps FEEDBACK_ALLOWANCE free too: the boot line must agree with it
                     "inside the allowance": floor.floor_tokens + REPLY + FEEDBACK_ALLOWANCE - 1}[room]
    assert floor.floor_tokens + REPLY + FEEDBACK_ALLOWANCE < full.needed, "the case: a gap to trim in"
    report = window.worst_window(con, snap, settings, "duckdb", _All(snap),
                                 http=_counting_server(window_tokens))
    import mnemiq.llm.window as window_module

    with caplog.at_level(logging.INFO):
        original = window_module.worst_window
        window_module.worst_window = lambda *a, **k: report
        try:
            _warn_prompt_window(settings, con, snap, None, _All(snap), frozenset())
        finally:
            window_module.worst_window = original
    text = caplog.text
    if room == "fits":
        assert "prompt window fits:" in text and "WARNING" not in text
    elif room == "trims":
        assert "fits only by withholding column descriptions" in text
        assert "TOO SMALL" not in text
    else:
        assert "prompt window TOO SMALL" in text, room


# --- gate review of the first version -----------------------------------------------------------

_PIECE = __import__("re").compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")


def _piece_count(system: str, user: str) -> int:
    """Words cost one token, every digit and punctuation mark another: a column name such as
    `step_001_time` is seven tokens in thirteen characters, prose about four characters a token --
    the split that made one average ratio undercount a trimmed prompt (3.96 vs 3.16 measured)."""
    return len(_PIECE.findall(system)) + len(_PIECE.findall(user))


def test_the_fitted_prompt_fits_the_servers_own_count_when_names_and_prose_count_differently():
    snap = _snapshot(120)
    packet = _packet(snap)
    fitter = _fitter(None)
    full = _piece_count(fitter.system(), user_prompt(packet))
    window_tokens = full + REPLY + FEEDBACK_ALLOWANCE - full // 4
    fitter = _fitter(window_tokens, count=lambda s, u: (_piece_count(s, u), window_tokens))

    fitted = fitter.fit(packet, snap, _grants(snap))

    sent, described = fitted.descriptions
    assert 0 < sent < described
    assert (_piece_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE
            <= window_tokens), "what is sent must fit the server's count, not the estimate's"


def test_a_server_that_gives_no_count_is_not_asked_on_every_question():
    snap = _snapshot()
    asked = []
    fitter = _fitter(None, count=lambda s, u: asked.append(1))
    fitter.fit(_packet(snap), snap, _grants(snap))
    fitter.fit(_packet(snap, "another question"), snap, _grants(snap))
    assert asked == [1]


def test_a_column_a_metric_or_dimension_names_ranks_with_the_named():
    from mnemiq.contract import Dimension, Metric
    from mnemiq.contract.values import MeasureExpr

    snap = _snapshot(8)
    packet = _packet(snap, question="anything at all")
    packet.definitions = []
    packet.metrics = [Metric(id="m1", label="cycle", status="certified", owner="o", grain="lot",
                             measure=MeasureExpr(expr="AVG(step_003_time)", source="wide_trace"),
                             time_dimension="step_000_time")]
    packet.dimensions = [Dimension(id="d1", label="by step", source="wide_trace",
                                   expr="step_004_time")]
    ranked = rank_columns(packet, snap, build_access_policy(snap, _grants(snap)))
    first = set(ranked[:3])
    assert {("wide_trace", "step_003_time"), ("wide_trace", "step_004_time")} <= first


def test_the_advisory_floor_is_the_heaviest_view_without_descriptions(caplog, monkeypatch):
    """Gate review: measured only for the view heaviest WITH descriptions, a view of many columns
    and short descriptions could be the heaviest without them and read as trims, not TOO SMALL."""
    tables = {"long_prose": (6, "x" * 2000), "many_columns": (90, "short")}
    snap = Snapshot(
        version="v1", source_id="s", created_at="2026-10-03T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="s", object_id=t, source_object=t,
                                       binding_type="table") for t in tables],
        columns=[Column(id=f"{t}.column_number_{i:03d}", object_id=t, name=f"column_number_{i:03d}",
                        data_type="text", description=d)
                 for t, (n, d) in tables.items() for i in range(n)])

    class _TwoRoles:
        def policy_roles(self):
            return ["prose", "wide"]

        def grants_for(self, identity):
            seen = {"prose": "long_prose", "wide": "many_columns"}
            return GrantSet(frozenset(seen[r] for r in identity.roles if r in seen))

    settings = Settings(llm_base_url="http://127.0.0.1:9/v1", llm_api_key="k", llm_model="m",
                        retrieval_k=1)
    con = duckdb.connect()
    by_view = {label: window.largest_prompts(con, snap, settings, "duckdb", grants,
                                             describe=lambda t, c: False)
               for label, grants in window.grant_sets(_TwoRoles(), settings)}
    heaviest_bare = max(len(s) + len(u) for s, u, _r, _c in by_view.values())
    report = window.worst_window(con, snap, settings, "duckdb", _TwoRoles(),
                                 http=_counting_server(1))
    assert report.who == "role prose", "the full prompt's heaviest view is the prose one"
    assert report.floor_tokens >= heaviest_bare // 4, "the floor is the wide view's"
    assert report.floor_who == "role wide", "and the report names the view it measured"

    # ...and so does the boot line, at a window where the floor fits and the full prompt does not.
    from mnemiq.runtime import _warn_prompt_window

    trims = window.worst_window(con, snap, settings, "duckdb", _TwoRoles(),
                                http=_counting_server(report.floor_tokens + REPLY
                                                      + FEEDBACK_ALLOWANCE))
    assert trims.floor_fits and trims.who == "role prose" and trims.floor_who == "role wide"
    monkeypatch.setattr(window, "worst_window", lambda *a, **k: trims)
    with caplog.at_level(logging.INFO):
        _warn_prompt_window(settings, con, snap, None, _TwoRoles(), frozenset())
    assert "(for role wide)" in caplog.text and "(for role prose)" not in caplog.text


# --- Codex review of #78: a characters-per-token ratio is not a bound ---------------------------

def _cjk_snapshot() -> Snapshot:
    """Descriptions in Chinese: three UTF-8 bytes a character, where 2.5 characters a token would
    guess under half a token each."""
    snap = _snapshot(60)
    return snap.model_copy(update={"columns": [
        c.model_copy(update={"description": "每一批次在生产线上记录的数值，按系统原样保存。" * 3})
        for c in snap.columns]})


def _bytes_count(system: str, user: str) -> int:
    """The worst a byte-level tokenizer can do: a token a byte."""
    return len(system.encode()) + len(user.encode())


def _between(fitter, packet) -> int:
    """A window the 2.5-characters-a-token guess says fits and the byte count says does not."""
    user = user_prompt(packet)
    guess = math.ceil((len(fitter.system()) + len(user)) / 2.5)
    bytes_ = _bytes_count(fitter.system(), user)
    assert guess + 1000 < bytes_, "the case: the guess and the bytes are far apart"
    return (guess + bytes_) // 2 + REPLY + FEEDBACK_ALLOWANCE


def test_a_token_dense_prompt_is_counted_not_waved_through_on_a_ratio():
    snap = _cjk_snapshot()
    packet = _packet(snap)
    window_tokens = _between(_fitter(None), packet)
    fitter = _fitter(window_tokens, count=lambda s, u: (_bytes_count(s, u), window_tokens))

    fitted = fitter.fit(packet, snap, _grants(snap))

    assert fitted is not packet, "the ratio said it fits; the server's count says it does not"
    assert (_bytes_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE
            <= window_tokens)


def test_without_a_count_a_declared_window_is_held_to_the_byte_bound():
    snap = _cjk_snapshot()
    packet = _packet(snap)
    window_tokens = _between(_fitter(None), packet)
    fitter = _fitter(window_tokens, count=lambda s, u: None)

    fitted = fitter.fit(packet, snap, _grants(snap))

    assert fitted is not packet
    assert (_bytes_count(fitter.system(), user_prompt(fitted)) + window.TEMPLATE_ALLOWANCE + REPLY
            + FEEDBACK_ALLOWANCE <= window_tokens), "trimmed to the byte bound"


# --- second Codex review and commit gate of #78 -------------------------------------------------

def _uneven_snapshot() -> Snapshot:
    """The first thirty columns (the ones the ranking reaches first, the question naming none)
    carry digit strings -- a token a digit -- and the rest long prose: an average cost per
    description, taken over both, undercounts the ones kept first."""
    snap = _snapshot(120)
    columns = []
    for i, c in enumerate(snap.columns):
        text = ("0123456789" * 8) if i < 30 else ("the value recorded for each lot, kept as written " * 4)
        columns.append(c.model_copy(update={"description": text}))
    return snap.model_copy(update={"columns": columns})


def test_only_a_prompt_the_server_counted_inside_the_budget_is_returned():
    snap = _uneven_snapshot()
    packet = _packet(snap, question="anything")
    probe = _fitter(None)
    full = _piece_count(probe.system(), user_prompt(packet))
    window_tokens = full + REPLY + FEEDBACK_ALLOWANCE - (3 * full) // 4
    fitter = _fitter(window_tokens, count=lambda s, u: (_piece_count(s, u), window_tokens))

    fitted = fitter.fit(packet, snap, _grants(snap))

    assert (_piece_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE
            <= window_tokens), "whatever the estimate did, what is sent fits the server's count"


def test_a_recount_that_fails_falls_back_to_the_counted_floor():
    snap = _snapshot(120)
    packet = _packet(snap)
    probe = _fitter(None)
    full = _piece_count(probe.system(), user_prompt(packet))
    window_tokens = full + REPLY + FEEDBACK_ALLOWANCE - full // 4
    answered = []

    def count_twice(system, user):  # the full prompt and the floor, then the server goes quiet
        answered.append(1)
        return (_piece_count(system, user), window_tokens) if len(answered) <= 2 else None

    fitted = _fitter(window_tokens, count=count_twice).fit(packet, snap, _grants(snap))
    assert fitted.descriptions == (0, len(snap.columns)), "unconfirmed: the floor, which was counted"


def test_the_servers_window_outranks_a_declared_one():
    """MNEMIQ_LLM_CONTEXT_WINDOW is the fallback for a server that reports none; a stale, larger
    declaration must not wave through a prompt the server will refuse."""
    snap = _snapshot()
    packet = _packet(snap)
    probe = _fitter(None)
    full = _piece_count(probe.system(), user_prompt(packet))
    real_window = full + REPLY + FEEDBACK_ALLOWANCE - full // 3
    fitter = _fitter(10**7, count=lambda s, u: (_piece_count(s, u), real_window))

    for question in ("total body weight per lot", "and again"):
        fitted = fitter.fit(_packet(snap, question), snap, _grants(snap))
        assert fitted.descriptions is not None, question
        assert (_piece_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE
                <= real_window), question


def test_the_heaviest_view_is_chosen_by_bytes_not_characters():
    """Commit gate: the boot check estimates in bytes without a count, so it must also choose the
    view in bytes -- a view of Chinese descriptions is shorter in characters and longer in bytes."""
    tables = {"ascii_view": "an English description of this column, kept " * 2,  # 90 chars, 90 bytes
              "cjk_view": "每一批次在生产线上记录的数值按系统原样保存。" * 2}  # 44 chars, 132 bytes
    snap = Snapshot(
        version="v1", source_id="s", created_at="2026-10-03T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="s", object_id=t, source_object=t,
                                       binding_type="table") for t in tables],
        columns=[Column(id=f"{t}.c{i:02d}", object_id=t, name=f"c{i:02d}", data_type="text",
                        description=d) for t, d in tables.items() for i in range(20)])

    class _ByTable:
        def policy_roles(self):
            return ["ascii", "cjk"]

        def grants_for(self, identity):
            seen = {"ascii": "ascii_view", "cjk": "cjk_view"}
            return GrantSet(frozenset(seen[r] for r in identity.roles if r in seen))

    settings = Settings(llm_base_url="http://127.0.0.1:9/v1", llm_api_key="k", llm_model="m",
                        retrieval_k=1, llm_context_window=1_000)
    con = duckdb.connect()
    prompts = {label: window.largest_prompts(con, snap, settings, "duckdb", grants)
               for label, grants in window.grant_sets(_ByTable(), settings)}
    by_chars = max(prompts, key=lambda k: len(prompts[k][0]) + len(prompts[k][1]))
    by_bytes = max(prompts, key=lambda k: window.byte_bound(prompts[k][0], prompts[k][1]))
    assert (by_chars, by_bytes) == ("role ascii", "role cjk"), "the case: the two orders disagree"

    import httpx

    no_count = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    report = window.worst_window(con, snap, settings, "duckdb", _ByTable(), http=no_count)
    assert report.who == "role cjk" and not report.counted_by_server


def test_a_server_window_that_shrinks_is_honoured_once_the_remembered_one_expires():
    """Third Codex review: the window learned once was kept forever, so a server restarted with a
    smaller one kept receiving prompts sized for the old. The case the expiry exists for: a prompt
    whose BYTES fit the old window, which the fast path would wave through unasked."""
    from mnemiq.llm.window import byte_bound
    from mnemiq.semantic import fit as fit_module

    snap = _snapshot()
    packet = _packet(snap)
    probe = _fitter(None)
    full = _piece_count(probe.system(), user_prompt(packet))
    roomy = byte_bound(probe.system(), user_prompt(_packet(snap, "again"))) + REPLY + FEEDBACK_ALLOWANCE + 500
    small = full + REPLY + FEEDBACK_ALLOWANCE - full // 3
    reported = [roomy]
    fitter = _fitter(None, count=lambda s, u: (_piece_count(s, u), reported[0]))

    assert fitter.fit(packet, snap, _grants(snap)) is packet, "fits the window first reported"
    reported[0] = small  # the server comes back smaller
    fitter._window_seen_at -= fit_module.WINDOW_TTL_S + 1  # and the remembered window has aged
    fitted = fitter.fit(_packet(snap, "again"), snap, _grants(snap))
    assert fitted.descriptions is not None, "re-learned, not waved through on the old window's bytes"
    assert _piece_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE <= small


def test_a_window_that_shrinks_during_one_fit_is_the_one_verified_against():
    """Fourth Codex review: the trim kept the budget it began with while its own counts could
    report a smaller window, and verified a candidate against the old one."""
    snap = _snapshot(120)
    packet = _packet(snap)
    probe = _fitter(None)
    full = _piece_count(probe.system(), user_prompt(packet))
    first = full + REPLY + FEEDBACK_ALLOWANCE - full // 4
    later = first - full // 4
    calls = []

    def shrinking(system, user):
        calls.append(1)
        return _piece_count(system, user), (first if len(calls) == 1 else later)

    fitter = _fitter(None, count=shrinking)
    fitted = fitter.fit(packet, snap, _grants(snap))
    assert len(calls) > 1
    assert _piece_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE <= later


def test_a_count_within_the_ttl_that_reports_a_smaller_window_is_obeyed_at_once():
    """The request re-reads the window after its own count: a fresh remembered window does not
    outvote the server's latest answer."""
    snap = _snapshot()
    packet = _packet(snap)
    probe = _fitter(None)
    tokens = _piece_count(probe.system(), user_prompt(packet))
    roomy = tokens + REPLY + FEEDBACK_ALLOWANCE + 100  # the bytes overflow it, the tokens fit
    small = tokens + REPLY + FEEDBACK_ALLOWANCE - tokens // 3
    reported = [roomy]
    fitter = _fitter(None, count=lambda s, u: (_piece_count(s, u), reported[0]))

    assert fitter.fit(packet, snap, _grants(snap)) is packet
    reported[0] = small  # within the TTL: the remembered window is still fresh
    fitted = fitter.fit(packet, snap, _grants(snap))
    assert fitted is not packet
    assert _piece_count(fitter.system(), user_prompt(fitted)) + REPLY + FEEDBACK_ALLOWANCE <= small


def test_an_expired_window_the_server_will_not_confirm_yields_to_the_declared_one():
    """Fifth Codex review: a failed refresh kept the expired window and backed off ten minutes."""
    from mnemiq.semantic import fit as fit_module

    snap = _snapshot()
    packet = _packet(snap)
    probe = _fitter(None)
    tokens = _piece_count(probe.system(), user_prompt(packet))
    declared = tokens + REPLY + FEEDBACK_ALLOWANCE - tokens // 3
    answers = [(10**6,)]

    def flaky(system, user):
        answer = answers[0]
        return None if answer is None else (_piece_count(system, user), answer[0])

    fitter = _fitter(declared, count=flaky)
    assert fitter.fit(packet, snap, _grants(snap)) is packet, "the server's roomy window rules"
    fitter._window_seen_at -= fit_module.WINDOW_TTL_S + 1
    answers[0] = None  # the refresh fails
    fitted = fitter.fit(_packet(snap, "again"), snap, _grants(snap))
    assert fitted.descriptions is not None, "fitted to the declared window, not the expired one"
    assert fitter._no_count_until - fit_module.time.monotonic() <= fit_module.TRANSIENT_RETRY_S


def test_a_floor_returned_after_the_window_shrank_below_it_says_so(caplog):
    snap = _snapshot(120)
    packet = _packet(snap)
    probe = _fitter(None)
    full = _piece_count(probe.system(), user_prompt(packet))
    first = full + REPLY + FEEDBACK_ALLOWANCE - full // 4
    calls = []

    def collapsing(system, user):  # full and floor counted at the first window, then it collapses
        calls.append(1)
        return _piece_count(system, user), (first if len(calls) <= 2 else REPLY)

    with caplog.at_level(logging.WARNING):
        fitted = _fitter(None, count=collapsing).fit(packet, snap, _grants(snap))
    assert fitted.descriptions[0] == 0
    assert "even with no column descriptions" in caplog.text


def test_a_server_that_keeps_failing_returns_to_the_long_back_off():
    from mnemiq.semantic import fit as fit_module

    snap = _snapshot()
    answers = [(10**6,)]
    fitter = _fitter(None, count=lambda s, u: None if answers[0] is None
                     else (_piece_count(s, u), answers[0][0]))
    fitter.fit(_packet(snap), snap, _grants(snap))  # counted once: the window is known
    answers[0] = None
    waits = []
    for _ in range(3):
        fitter._window_seen_at -= fit_module.WINDOW_TTL_S + 1
        fitter._no_count_until = None
        fitter.fit(_packet(snap, "again"), snap, _grants(snap))
        waits.append(fitter._no_count_until - fit_module.time.monotonic())
    assert waits[0] <= fit_module.TRANSIENT_RETRY_S and waits[1] <= fit_module.TRANSIENT_RETRY_S
    assert fit_module.TRANSIENT_RETRY_S < waits[2] <= fit_module.NO_COUNT_RETRY_S

    # A success in between starts the count again: a server that blips now and then stays short.
    answers[0] = (10**6,)
    fitter._no_count_until = None
    fitter._window_seen_at -= fit_module.WINDOW_TTL_S + 1
    fitter.fit(_packet(snap, "healthy"), snap, _grants(snap))
    answers[0] = None
    fitter._window_seen_at -= fit_module.WINDOW_TTL_S + 1
    fitter.fit(_packet(snap, "blip"), snap, _grants(snap))
    assert fitter._no_count_until - fit_module.time.monotonic() <= fit_module.TRANSIENT_RETRY_S


# --- the follow-up: one wide table must not take the whole budget -------------------------------

def _wide_and_narrow() -> Snapshot:
    """A 100-column table whose every description says "ingot" and "batch", and a six-column one
    whose descriptions do not -- the partner shape that sent most descriptions to the wide table and
    left the batch table, holding the column the answer needs, nearly bare."""
    tables = {"wide": (100, "Measured for each ingot and batch along the production line."),
              "batch": (6, "Recorded once per lot when the run closes.")}
    return Snapshot(
        version="v1", source_id="s", created_at="2026-10-04T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="s", object_id=t, source_object=t,
                                       binding_type="table") for t in tables],
        columns=[Column(id=f"{t}.col_{i:03d}", object_id=t, name=f"col_{i:03d}", data_type="text",
                        description=d) for t, (n, d) in tables.items() for i in range(n)])


def test_the_rest_of_the_budget_goes_in_turns_across_tables():
    snap = _wide_and_narrow()
    packet = _packet(snap, question="ingot production by batch")
    ranked = rank_columns(packet, snap, build_access_policy(snap, _grants(snap)))
    assert [t for t, _c in ranked[:12]].count("batch") == 6, "the narrow table's six come in the first twelve"
    assert [t for t, _c in ranked[:4]] in (["wide", "batch"] * 2, ["batch", "wide"] * 2)


def test_a_wide_table_whose_descriptions_match_the_question_does_not_starve_the_others():
    snap = _wide_and_narrow()
    packet = _packet(snap, question="ingot production by batch")
    probe = _fitter(None)
    bare = replace(packet, cards=[RetrievedCard(object_id=c.object_id, card=c.text, score=1.0)
                                  for c in build_cards(snap, describe=lambda t, c: False)])
    one = len(snap.columns[0].description) // 4
    room = math.ceil((_tokens(probe, bare) + 12 * one) * 1.05) + REPLY + FEEDBACK_ALLOWANCE
    fitter = _fitter(room, count=lambda s, u: (len(s + u) // 4, room))

    fitted = fitter.fit(packet, snap, _grants(snap))
    narrow = next(c.card for c in fitted.cards if c.object_id == "batch")
    sent, _total = fitted.descriptions
    assert 6 <= sent < 40, "the case: room for a few, not all, and not none"
    assert narrow.count("Recorded once per lot") >= min(6, sent // 2), "the narrow table keeps its share"


# -- measure: whether what `fit` sends fits, for the table-search check ----------------------------------------------


def test_measure_says_a_packet_over_the_window_does_not_fit():
    from mnemiq.semantic.fit import PromptFit

    snap = _snapshot(width=400)
    fit = _fitter(2_000).measure(_packet(snap), snap, _grants(snap))
    assert isinstance(fit, PromptFit)
    assert fit.fits is False and fit.counted_by == "estimate" and fit.tokens > fit.budget


def test_measure_counts_as_fit_does():
    snap = _snapshot()
    fit = _fitter(None, count=lambda s, u: (len(s + u) // 4, 10_000_000)).measure(_packet(snap), snap, _grants(snap))
    assert fit.counted_by == "server" and fit.fits is True and fit.budget == 10_000_000 - fit.reserve


def test_measure_without_a_window_cannot_say():
    snap = _snapshot()
    fit = _fitter(None, count=lambda s, u: None).measure(_packet(snap), snap, _grants(snap))
    assert fit.fits is None and fit.budget is None


# -- business names: what a company's own data dictionary calls a column ---------------------------------------------

_LOSS_DATE = ("The calendar day on which the insured loss happened, as the adjuster recorded it on the first notice of "
              "loss and confirmed later from the police or fire report.")
_CLM_AMT = ("The money the policyholder asked the insurer to pay, in the policy's currency, before any deductible, "
            "recovery or reinsurance share is taken off, as first entered by the adjuster.")


def _named_pair(**second) -> Snapshot:
    """One table, two described columns, the second carrying the business names under test. Nothing else favours the
    second: neither its name nor its description shares a word with the questions below, and Korean holds no word the
    fitter's word pattern reads, so without its names the two tie and the snapshot's order puts the first ahead."""
    return Snapshot(
        version="v1", source_id="acme_insurance", created_at="2026-12-09T00:00:00Z",
        source_bindings=[SourceBinding(id="sb:claims", source_id="acme_insurance", object_id="claims",
                                       source_object="claims", binding_type="table")],
        columns=[Column(id="claims.loss_date", object_id="claims", name="LOSS_DATE", data_type="DATE",
                        description=_LOSS_DATE),
                 Column(id="claims.clm_amt", object_id="claims", name="CLM_AMT", data_type="NUMBER",
                        description=_CLM_AMT, **second)])


def test_a_question_holding_a_business_name_names_its_column():
    """Contained, not matched as a word: Korean attaches particles to words, so the question asks after `청구액은`."""
    snap = _named_pair(names=["청구액"])
    question = "청구액은 얼마인가?"
    ranked = rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == ("claims", "CLM_AMT")

    # ...and a window with room for one description spends it on that column.
    packet = _packet(snap, question)
    bare = replace(packet, cards=[RetrievedCard(object_id=c.object_id, card=c.text, score=1.0)
                                  for c in build_cards(snap, describe=lambda t, c: False)])
    one = len(_CLM_AMT) // 4
    window_tokens = _tokens(_fitter(None), bare) + one + one // 2 + REPLY + FEEDBACK_ALLOWANCE
    fitted = _fitter(window_tokens, count=lambda s, u: (len(s + u) // 4, window_tokens)).fit(
        packet, snap, _grants(snap))
    assert fitted.descriptions == (1, 2)
    assert _CLM_AMT in fitted.cards[0].card and _LOSS_DATE not in fitted.cards[0].card


def test_a_question_sharing_words_with_a_business_name_ranks_its_column_by_them():
    """A name the question does not hold whole still counts the words they share, as a description's do."""
    snap = _named_pair(names=["Gross claim amount"])
    question = "what is the total claim amount"
    assert "gross claim amount" not in question, "the case: not named, only worded"
    ranked = rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == ("claims", "CLM_AMT")


@pytest.mark.parametrize("blank", ["", " "])
def test_a_blank_business_name_names_no_column(blank):
    """The empty name is contained in every question, and a space in nearly every one."""
    snap = _named_pair(names=[blank])
    ranked = rank_columns(_packet(snap, "청구액은 얼마인가?"), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == ("claims", "LOSS_DATE")


def test_an_ascii_business_name_names_its_column_only_as_a_word():
    """An English name is a word, and a short one sits inside many others: "ID" is in "paid". Contained text is kept for
    a name holding any other character, whose language may attach particles to it."""
    snap = _named_pair(names=["ID"])
    policy = build_access_policy(snap, _grants(snap))
    assert rank_columns(_packet(snap, "how many claims were paid last year"), snap, policy)[0] == ("claims", "LOSS_DATE")
    assert rank_columns(_packet(snap, "which id was paid"), snap, policy)[0] == ("claims", "CLM_AMT")
    # Beside ASCII letters, where a word boundary would not hold it, a Korean name is still held.
    korean = _named_pair(names=["청구액"])
    asked = _packet(korean, "청구액TOP10은?")
    assert rank_columns(asked, korean, build_access_policy(korean, _grants(korean)))[0] == ("claims", "CLM_AMT")


def test_a_column_with_names_and_no_description_is_not_ranked_even_when_named():
    """Its names are on its line whatever the window, so the fitter has nothing of it to choose; ranked, it would spend
    its table's turn on a column with nothing to send."""
    snap = _named_pair(names=["청구액"])
    snap = snap.model_copy(update={"columns": [snap.columns[0],
                                               snap.columns[1].model_copy(update={"description": None})]})
    packet = _packet(snap, "청구액은 얼마인가?")
    assert "- CLM_AMT (NUMBER) [청구액]" in packet.cards[0].card.splitlines()
    assert rank_columns(packet, snap, build_access_policy(snap, _grants(snap))) == [("claims", "LOSS_DATE")]


def test_a_business_name_broken_across_lines_names_its_column_as_its_card_shows_it():
    """The fitter reads a name as the card line shows it, each run of space one space, so a name a dictionary broke
    across lines still names its column. The loss date shares more of this question's words, and leads unless named."""
    question = "what claim amount was paid on each loss date"
    plain = _named_pair()
    assert rank_columns(_packet(plain, question), plain, build_access_policy(plain, _grants(plain)))[0] == (
        "claims", "LOSS_DATE")
    snap = _named_pair(names=["Claim\namount"])
    ranked = rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == ("claims", "CLM_AMT")


def _named_beside_a_join_key(names: list[str]) -> Snapshot:
    """`_named_pair` with the loss date a join key. A join key ranks ahead of a column sharing the question's words, and
    a column the question names ranks ahead of both, so the first column says whether the question held the name."""
    snap = _named_pair(names=names)
    return snap.model_copy(update={"relationships": [Relationship(**{
        "id": "r1", "from": "claims", "to": "catastrophes", "cardinality": "many_to_one",
        "join_keys": [JoinKey(left="LOSS_DATE", right="EVENT_DATE")]})]})


@pytest.mark.parametrize(("name", "question", "held"), [
    ("SUM", "résumé of the adjuster's notes", False),   # inside a word with accents
    ("SUM", "RÉSUMÉ of the adjuster's notes", False),
    ("NG", "người khai báo", False),                     # Latin Extended-B and Extended Additional letters
    ("CAFE", "cafe\u0301 claims by region", False),     # an accent written as a combining mark
    ("SUM", "sum of claims last year", True),
    ("QTY", "qty×price per claim", True),               # a multiplication sign is no letter
    ("ID", "고객ID는 무엇인가?", True),                    # Korean attaches particles and nouns to an abbreviation
    ("ID", "how many claims were paid", False),         # inside an ASCII word
])
def test_an_ascii_business_name_is_held_only_where_no_latin_letter_touches_it(name, question, held):
    """An ASCII name is a word, and a word of a Latin-script language runs on through its accented letters: "SUM" is not
    in "résumé". Any other character ends it, Korean's included, since Korean writes an abbreviation into a word."""
    snap = _named_beside_a_join_key([name])
    ranked = rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == (("claims", "CLM_AMT") if held else ("claims", "LOSS_DATE"))


def test_a_korean_word_a_business_name_shares_with_the_question_ranks_its_column():
    """The question holds one word of the name, `보험금`, and not the name: no column is named, and the shared word
    is the only thing favouring the second column. It counts as a shared word, particle and all (`보험금은` would hold
    it too), so the one description the window has room for goes to that column."""
    snap = _named_pair(names=["보험금 청구액"])
    question = "보험금 지급 현황은?"
    ranked = rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == ("claims", "CLM_AMT")

    packet = _packet(snap, question)
    bare = replace(packet, cards=[RetrievedCard(object_id=c.object_id, card=c.text, score=1.0)
                                  for c in build_cards(snap, describe=lambda t, c: False)])
    one = len(_CLM_AMT) // 4
    window_tokens = _tokens(_fitter(None), bare) + one + one // 2 + REPLY + FEEDBACK_ALLOWANCE
    fitted = _fitter(window_tokens, count=lambda s, u: (len(s + u) // 4, window_tokens)).fit(
        packet, snap, _grants(snap))
    assert fitted.descriptions == (1, 2)
    assert _CLM_AMT in fitted.cards[0].card and _LOSS_DATE not in fitted.cards[0].card


def test_a_one_character_word_of_a_business_name_is_never_shared():
    """One Korean character sits inside a great many words (`총` in `총액`, `총계`), so it is no evidence."""
    snap = _named_pair(names=["총 지급액"])
    ranked = rank_columns(_packet(snap, "총 보험금 현황은?"), snap, build_access_policy(snap, _grants(snap)))
    assert ranked[0] == ("claims", "LOSS_DATE")


_MARKS = chr(0x301) * 2  # two combining acute accents, with no letter under them


def _nfd(text: str) -> str:
    """`text` decomposed: a Korean syllable as its jamo, an accented letter as its letter and its accent."""
    return unicodedata.normalize("NFD", text)


@pytest.mark.parametrize(("name", "question"), [
    ("A", "rank a claim by its amount"),
    ("%", "loss ratio % by month"),
    ("액", "청구액은 얼마인가?"),
    ("※", "※ 참고: 청구 현황"),
    ("A%", "what a% of claims closed"),      # two characters, one letter
    ("액!", "청구액! 얼마인가?"),
    (_MARKS, f"x{_MARKS} values"),
])
def test_a_business_name_of_fewer_than_two_letters_names_no_column(name, question):
    """One letter, or none, sits inside a great many questions, so a name holding fewer than two letters names no
    column, though the question holds it."""
    snap = _named_beside_a_join_key([name])
    assert rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))[0] == (
        "claims", "LOSS_DATE")


@pytest.mark.parametrize(("name", "question"), [("ID", "claims by id"), ("보험", "보험 청구 현황은?")])
def test_a_business_name_of_two_letters_names_its_column(name, question):
    snap = _named_beside_a_join_key([name])
    assert rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))[0] == (
        "claims", "CLM_AMT")


def test_the_ascii_letters_of_a_mixed_business_name_word_are_shared_words_too():
    """`KRW환산금액` is one word holding Korean, matched whole where the question contains it, and its ASCII letters
    are a word the word pattern reads, as in a description: a question about `krw` shares it."""
    snap = _named_pair(names=["KRW환산금액"])
    assert rank_columns(_packet(snap, "total krw by month"), snap, build_access_policy(snap, _grants(snap)))[0] == (
        "claims", "CLM_AMT")


def test_a_business_name_and_the_question_are_matched_in_their_composed_form():
    """A syllable can be written as one character or as its jamo (NFC or NFD), and a name and a question need not agree
    on which: each is read composed before it is matched, as a whole name and word by word."""
    assert _nfd("청구액") != "청구액"
    for name, question in ((_nfd("청구액"), "청구액은 얼마인가?"), ("청구액", _nfd("청구액은 얼마인가?"))):
        snap = _named_beside_a_join_key([name])
        assert rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))[0] == (
            "claims", "CLM_AMT")
    shared = _named_pair(names=[_nfd("보험금 청구액")])
    assert rank_columns(_packet(shared, "보험금 지급 현황은?"), shared, build_access_policy(shared, _grants(shared)))[
        0] == ("claims", "CLM_AMT")


def test_a_decomposed_syllable_is_one_letter():
    """Three jamo are one syllable: a one-syllable name or word decomposed counts one letter, and so names nothing and
    shares nothing, as it would composed."""
    assert len(_nfd("액")) == 3
    snap = _named_beside_a_join_key([_nfd("액")])
    asked = _packet(snap, _nfd("청구액은 얼마인가?"))
    assert rank_columns(asked, snap, build_access_policy(snap, _grants(snap)))[0] == ("claims", "LOSS_DATE")
    pair = _named_pair(names=[_nfd("총 지급액")])
    asked = _packet(pair, _nfd("총 보험금 현황은?"))
    assert rank_columns(asked, pair, build_access_policy(pair, _grants(pair)))[0] == ("claims", "LOSS_DATE")


def test_a_word_of_a_business_name_is_shared_only_with_two_letters():
    """The floor counts letters, not characters: `총!` is two characters and one letter, and shares nothing."""
    snap = _named_pair(names=["총! 지급액"])
    asked = _packet(snap, "총! 보험금 현황은?")
    assert rank_columns(asked, snap, build_access_policy(snap, _grants(snap)))[0] == ("claims", "LOSS_DATE")


def _first(snap: Snapshot, question: str) -> tuple[str, str]:
    return rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap)))[0]


@pytest.mark.parametrize(("name", "question"), [("보험사", "보험상품 현황은?"), ("비자", "비장 검사 결과는?")])
def test_a_korean_name_is_matched_by_its_syllables_not_their_jamo(name, question):
    """`보험사` is not in `보험상품`: `사` and `상` are two syllables. Decomposed into jamo, `사` is the start of `상`, so a
    name matched decomposed would be held by a word it is not in. Matched composed, it names nothing and shares
    nothing here."""
    assert _first(_named_beside_a_join_key([name]), question) == ("claims", "LOSS_DATE")
    assert _first(_named_pair(names=[f"{name} 지급액"]), question) == ("claims", "LOSS_DATE")


@pytest.mark.parametrize(("name", "question"), [("Résumé", "sum of the adjuster notes"),
                                                ("Numéro", "claim num by region")])
def test_an_accented_name_shares_no_piece_of_itself_as_an_ascii_word(name, question):
    """Letters with accents belong to the word: `Résumé` holds no word `sum`, nor `Numéro` a word `num`."""
    assert _first(_named_pair(names=[name]), question) == ("claims", "LOSS_DATE")


def test_a_one_letter_name_counts_its_letters_as_written_not_as_case_folded():
    """`ß` is one letter, though it case-folds to two (`ss`)."""
    assert _first(_named_beside_a_join_key(["ß"]), "ß of claims") == ("claims", "LOSS_DATE")


def test_a_description_and_the_question_are_compared_in_their_composed_form():
    """A description stored decomposed shares the question's words as the same description stored composed does."""
    composed = "Café and bistro sales."
    for description in (composed, _nfd(composed)):
        snap = _named_pair()
        snap = snap.model_copy(update={"columns": [snap.columns[0],
                                                   snap.columns[1].model_copy(update={"description": description})]})
        assert _first(snap, "café revenue last year") == ("claims", "CLM_AMT"), ascii(description)


@pytest.mark.parametrize(("name", "question"), [("No", "claims with no adjuster"), ("IS", "which claim is open"),
                                                ("OR", "paid or open claims"), ("AS", "open claims as of today")])
def test_a_business_name_that_is_a_stop_word_names_no_column(name, question):
    """A word the fitter reads past in every question (`_STOP`) names nothing as a business name either."""
    assert _first(_named_beside_a_join_key([name]), question) == ("claims", "LOSS_DATE")


def _beside_a_key_and_a_peer(names: list[str]) -> Snapshot:
    """`_named_pair` with a described join key ahead of both columns: the key leads, and then the two columns, which
    nothing else tells apart, follow in the snapshot's order unless a shared word moves the named one up."""
    snap = _named_pair(names=names)
    key = Column(id="claims.claim_id", object_id="claims", name="CLAIM_ID", data_type="NUMBER",
                 description="Identifies the record.")
    return snap.model_copy(update={
        "columns": [key, *snap.columns],
        "relationships": [Relationship(**{"id": "r1", "from": "claims", "to": "payments",
                                          "cardinality": "one_to_many",
                                          "join_keys": [JoinKey(left="CLAIM_ID", right="CLAIM_ID")]})]})


@pytest.mark.parametrize(("name", "question"), [("SUM", "résumé please"), ("2024", "claims in 2024"),
                                                ("A12", "status of a12 claims")])
def test_a_business_name_shares_only_whole_words_of_two_letters(name, question):
    """`sum` is a piece of `résumé`, not a word of it, on the question's side as on the name's; `2024` and `A12` hold
    fewer than two letters. None of them moves the column ahead of an ordinary peer, beside a join key or not."""
    assert _first(_named_pair(names=[name]), question) == ("claims", "LOSS_DATE")
    snap = _beside_a_key_and_a_peer([name])
    assert rank_columns(_packet(snap, question), snap, build_access_policy(snap, _grants(snap))) == [
        ("claims", "CLAIM_ID"), ("claims", "LOSS_DATE"), ("claims", "CLM_AMT")]


def test_a_name_written_with_a_letter_outside_ascii_is_held_as_contained_text_though_it_folds_to_ascii():
    """`Straße` folds to `strasse`, all ASCII, but is written with `ß`: it is held as contained text, as `청구액` is, so
    `Straßenbahn` names its column."""
    assert _first(_named_beside_a_join_key(["Straße"]), "Straßenbahn claims by line") == ("claims", "CLM_AMT")


# --- M530: every count of the writer's prompt renders the writer's own layout --------------------------------------


LAYOUTS = ("question_first", "question_last")


def _laid(layout: str, window_tokens: int | None, count) -> PromptFitter:
    return replace(_fitter(window_tokens, count=count), layout=layout)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_counter_is_handed_the_message_the_writer_sends(layout):
    """At the first count and in `measure`, the user message counted is the one the writer sends under its layout."""
    from mnemiq.generate.prompts import writer_user_prompt

    snap, counted = _snapshot(), []
    packet = _packet(snap)
    fitter = _laid(layout, None, lambda s, u: counted.append(u) or (len(s + u) // 4, 10**9))
    fitter.measure(packet, snap, _grants(snap))
    assert counted and set(counted) == {writer_user_prompt(packet, layout)}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_trimmed_prompt_is_counted_in_the_writers_layout(layout):
    """Past the window, every candidate the trim counts is laid out as the writer lays it out."""
    snap, counted = _snapshot(), []
    packet = _packet(snap)
    full = (len(_fitter(None).system()) + len(user_prompt(packet))) // 4
    budget = full + REPLY + FEEDBACK_ALLOWANCE - 200
    fitter = _laid(layout, None, lambda s, u: counted.append(u) or (len(s + u) // 4, budget))
    fitted = fitter.fit(packet, snap, _grants(snap))
    assert fitted is not packet and len(counted) > 1
    asked = f"QUESTION: {packet.question}"
    if layout == "question_last":
        assert all(u.endswith(asked) for u in counted)
    else:
        assert all(u.startswith(asked) for u in counted)


# A stand-in for a tokenizer that merges a word with the line break after it, as BPE vocabularies do: the two layouts hold
# the same characters with their separators moved, so they count apart only by such merges (Codex measured 451 against
# 452 tokens with Qwen2.5's).
_MERGING = __import__("re").compile(r"[A-Za-z]+\n*|\d|[^\sA-Za-z\d]|\n+")


def _merged(system: str, user: str) -> int:
    return len(_MERGING.findall(system)) + len(_MERGING.findall(user))


def test_at_the_budget_boundary_the_writers_layout_decides_whether_the_prompt_fits():
    """A budget one layout's text just fits and the other's just misses: a fitter counting the default layout's text
    whatever the writer uses would send the writer's prompt past the window, or trim one that fits (M530)."""
    from mnemiq.generate.prompts import writer_user_prompt

    snap = _snapshot()
    packet = _packet(snap)
    system = _fitter(None).system()
    size = {layout: _merged(system, writer_user_prompt(packet, layout)) for layout in LAYOUTS}
    assert size["question_first"] != size["question_last"]
    smaller, larger = sorted(LAYOUTS, key=size.get)
    window_tokens = size[smaller] + REPLY + FEEDBACK_ALLOWANCE  # the smaller fits exactly; the larger does not
    for layout, fits in ((smaller, True), (larger, False)):
        fitter = _laid(layout, None, lambda s, u: (_merged(s, u), window_tokens))
        assert (fitter.fit(packet, snap, _grants(snap)) is packet) is fits, layout


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_window_check_renders_the_writers_layout(layout):
    """The boot window check sizes the prompt the writer would send under the deployment's layout."""
    snap = _snapshot()
    settings = Settings(prompt_layout=layout, retrieval_k=2)
    _system, bound, real, _cards = window.largest_prompts(duckdb.connect(), snap, settings, "duckdb", _grants(snap))
    for user in (bound, real):
        if layout == "question_last":
            assert user.endswith("QUESTION: ") and not user.startswith("QUESTION:")
        else:
            assert user.startswith("QUESTION: ")


def test_the_fitter_for_a_deployment_takes_its_layout():
    from mnemiq.semantic.fit import fitter_for

    assert fitter_for(Settings(prompt_layout="question_last"), "duckdb").layout == "question_last"
    assert fitter_for(Settings(), "duckdb").layout == "question_first"


def test_the_fitters_positional_fields_keep_their_order():
    """The writer's layout is the fitter's newest field, so a caller building it positionally sets the question limit
    where it always did."""
    fitter = PromptFitter("duckdb", "cards", 10, False, False, "none", "full", None, None, 10)
    assert fitter.max_question_chars == 10 and fitter.layout == "question_first"

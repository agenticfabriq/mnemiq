import pytest

from mnemiq.authz.grants import DenyAll, GrantSet
from mnemiq.contract import Column, Definition, IdentityContext, Snapshot, SourceBinding
from mnemiq.llm.embeddings import FakeEmbedder
from mnemiq.semantic.retrieval import retrieve
from mnemiq.semantic.store import build_index
from mnemiq.store.bootstrap import init_store


class _StaticAuthz:
    def __init__(self, *objects):
        self._grants = GrantSet(frozenset(objects))

    def grants_for(self, identity):
        return self._grants


_TABLES = {
    "claim": "claim_identifier",
    "policy": "policy_identifier",
    "layoff_plan": "headcount_reduction",
}


def _snapshot() -> Snapshot:
    return Snapshot(
        version="v1",
        source_id="acme",
        created_at="2026-07-13T00:00:00Z",
        source_bindings=[
            SourceBinding(
                id=f"sb:{t}", source_id="acme", object_id=t, source_object=t, binding_type="table"
            )
            for t in _TABLES
        ],
        columns=[
            Column(id=f"{t}.{c}", object_id=t, name=c, data_type="text")
            for t, c in _TABLES.items()
        ],
    )


def _con(tmp_path):
    con = init_store(str(tmp_path / "s.duckdb"))
    build_index(con, _snapshot(), FakeEmbedder())
    return con


def _identity():
    return IdentityContext(tenant_id="t1", principal_id="u1", roles=["analyst"])


def test_retrieves_the_lexically_matching_card(tmp_path):
    packet = retrieve(
        _con(tmp_path),
        "claim_identifier",
        _identity(),
        _StaticAuthz("claim", "policy"),
        FakeEmbedder(), withheld=None
    )
    assert packet.cards[0].object_id == "claim"
    assert "claim_identifier" in packet.cards[0].card


def test_an_unauthorized_table_is_invisible_even_when_it_is_the_best_match(tmp_path):
    # the question is *about* the forbidden table -- it would win every ranking
    packet = retrieve(
        _con(tmp_path),
        "headcount_reduction layoff_plan",
        _identity(),
        _StaticAuthz("claim", "policy"),
        FakeEmbedder(), withheld=None
    )
    ids = {c.object_id for c in packet.cards}
    assert "layoff_plan" not in ids

    # and nothing about it leaks -- not the name, not its existence
    blob = " ".join(c.card for c in packet.cards)
    assert "layoff" not in blob and "headcount" not in blob


def test_a_width_mismatch_on_the_read_path_is_named_not_a_raw_duckdb_crash(tmp_path):
    """Reviewer-caught: `retrieve()` ran `array_cosine_similarity` unguarded, so an operator who
    pointed MNEMIQ_EMBED_MODEL at a narrower local embedder -- with the store never rebuilt for
    it, refused or otherwise -- got `duckdb.BinderException: Array arguments must be of the same
    size` on every `ask`, with none of the write path's named remedy. `pytest.raises(RuntimeError)`
    is itself the assertion that matters here: the unguarded crash is a duckdb.Error, not a
    RuntimeError, so this fails outright (uncaught) if the guard is removed."""
    con = _con(tmp_path)  # built at 1536, FakeEmbedder's default width
    with pytest.raises(RuntimeError) as exc_info:
        retrieve(
            con, "claim_identifier", _identity(), _StaticAuthz("claim", "policy"),
            FakeEmbedder(dim=1024), withheld=None
        )
    message = str(exc_info.value)
    assert "1536" in message and "1024" in message


def test_no_grants_means_an_empty_packet(tmp_path):
    packet = retrieve(_con(tmp_path), "claim", _identity(), DenyAll(), FakeEmbedder(), withheld=None)
    assert packet.cards == []


def test_packet_carries_the_cache_key_material(tmp_path):
    authz = _StaticAuthz("claim", "policy")
    packet = retrieve(_con(tmp_path), "claim", _identity(), authz, FakeEmbedder(), withheld=None)

    assert packet.question == "claim"
    assert packet.grant_fingerprint == authz.grants_for(_identity()).fingerprint
    assert packet.enrichment_version == "v1"
    assert packet.definitions == [] and packet.examples == []  # Plans 06/08 fill these


def test_k_bounds_the_packet(tmp_path):
    packet = retrieve(
        _con(tmp_path),
        "identifier",
        _identity(),
        _StaticAuthz("claim", "policy", "layoff_plan"),
        FakeEmbedder(),
        k=1, withheld=None
    )
    assert len(packet.cards) == 1


def test_retrieve_fills_definitions_access_scoped(tmp_path):
    definition = Definition(
        id="def-claim", term="claim", domain="claims",
        definition="A demand for payment under a policy.", bound_objects=["claim"],
    )
    con = _con(tmp_path)

    packet = retrieve(
        con, "how many claims?", _identity(), _StaticAuthz("claim", "policy"),
        FakeEmbedder(), definitions=[definition], withheld=None
    )
    assert packet.definitions == [definition]

    packet = retrieve(
        con, "how many claims?", _identity(), _StaticAuthz("policy"),
        FakeEmbedder(), definitions=[definition], withheld=None
    )
    assert packet.definitions == []  # binds an ungranted table: never shown


def test_no_grants_means_no_definitions_either(tmp_path):
    definition = Definition(
        id="def-claim", term="claim", domain="claims",
        definition="A demand for payment under a policy.", bound_objects=["claim"],
    )
    packet = retrieve(
        _con(tmp_path), "how many claims?", _identity(), DenyAll(),
        FakeEmbedder(), definitions=[definition], withheld=None
    )
    assert packet.definitions == []


def test_attach_facts_inserts_block_after_table_line():
    from mnemiq.contract import TableFacts
    from mnemiq.semantic.retrieval import RetrievedCard, _attach_facts

    card = RetrievedCard(object_id="claim", card="TABLE claim\nCOLUMNS:\n- amount", score=1.0)
    _attach_facts([card], [TableFacts(object_id="claim", grain="one row per claim")],
                  grants=GrantSet(frozenset({"claim"})), columns=[], relationships=[])
    assert card.card.startswith("TABLE claim\nGRAIN: one row per claim\nCOLUMNS:")
    # a table with no facts is untouched
    other = RetrievedCard(object_id="party", card="TABLE party\nCOLUMNS:", score=1.0)
    _attach_facts([other], [TableFacts(object_id="claim", grain="x")],
                  grants=GrantSet(frozenset({"claim"})), columns=[], relationships=[])
    assert other.card == "TABLE party\nCOLUMNS:"


def test_attach_facts_keeps_ddl_parseable():
    """The block cannot go after the FIRST line when the first line is `CREATE TABLE x (`.

    That splice put `GRAIN:`/`GOTCHAS:` between the header and the first column and handed
    the generator malformed DDL -- the one thing the ddl form exists to avoid. Review caught
    it before it landed; no TEST could have, because the default-style assertion in
    `test_attach_facts_inserts_block_after_table_line` was the only fact assertion here.
    """
    import sqlite3

    from mnemiq.contract import TableFacts
    from mnemiq.semantic.retrieval import RetrievedCard, _attach_facts

    ddl = 'CREATE TABLE frpm (\n    cdscode text,\n    "Enrollment (K-12)" real\n);'
    card = RetrievedCard(object_id="frpm", card=ddl, score=1.0)
    _attach_facts(
        [card],
        [TableFacts(object_id="frpm", grain="one row per school-year",
                    gotchas=["nulls in enrollment"])],
        card_style="ddl", grants=GrantSet(frozenset({"frpm"})), columns=[], relationships=[],
    )

    assert "GRAIN" in card.card, "the facts have to arrive at all, or this proves nothing"
    header, _, body = card.card.partition("\n")
    assert header == "CREATE TABLE frpm ("
    assert body.startswith("    cdscode text,"), "facts spliced ahead of the first column"
    # The strongest available check: SQLite is the authority on whether it is legal DDL.
    sqlite3.connect(":memory:").executescript(card.card)


def test_retrieve_hands_attach_facts_the_style_it_rendered_with(tmp_path):
    """`retrieve` is the only thing that can reach `_attach_facts` in a deployment.

    Asserting the helper leaves the wiring open: dropping the third argument at the call
    site sends every ddl card back down the splice path, and the helper's own guard stays
    green because it passes `card_style` itself. Two things have to agree here -- the form
    `build_cards` rendered and the placement `_attach_facts` chose -- and only the real
    function decides both.
    """
    import sqlite3

    from mnemiq.contract import TableFacts

    con, snapshot = _con(tmp_path), _snapshot()
    facts = [TableFacts(object_id="claim", grain="one row per claim",
                        gotchas=["settled claims are excluded"])]

    def claim_card(**kwargs):
        packet = retrieve(con, "claim_identifier", _identity(),
                          _StaticAuthz("claim", "policy"), FakeEmbedder(),
                          table_facts=facts, snapshot=snapshot, withheld=None, **kwargs)
        return next(c.card for c in packet.cards if c.object_id == "claim")

    ddl = claim_card(card_style="ddl")
    assert ddl.startswith("CREATE TABLE claim ("), "the ddl style did not reach the render"
    assert "GRAIN" in ddl, "the facts did not arrive, so placement proves nothing"
    sqlite3.connect(":memory:").executescript(ddl)

    # The negative half. Without it, hardcoding either side to "ddl" satisfies everything
    # above: the two halves agree, on a form nobody asked for, and the default operator is
    # served it with nothing on screen saying so. No number belongs in this comment -- the
    # 50.5%/35.7% pair was measured for one external model, and which form is BETTER is not
    # what is wrong with serving the form that was not configured.
    cards = claim_card()
    assert "CREATE TABLE" not in cards
    # `in cards` would pass on `-- GRAIN: ...` too, so it cannot tell spliced from commented
    # -- the exact thing this half exists to pin. Anchor it to the position instead.
    assert cards.startswith("TABLE claim\nGRAIN: one row per claim")


def test_retrieve_examples_by_question_similarity_and_access_scope(tmp_path):
    from mnemiq.contract import Column, Example, Snapshot
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.semantic.retrieval import _retrieve_examples
    from mnemiq.semantic.store import build_example_index
    from mnemiq.store.bootstrap import init_store

    con = init_store(str(tmp_path / "s.duckdb"))
    snap = Snapshot(
        version="v1", source_id="acme", created_at="t",
        columns=[Column(id="claim.n", object_id="claim", name="n")],
        examples=[
            Example(question="how many claims?", sql="SELECT count(*) FROM claim",
                    tables=["claim"], object_id="claim"),
            Example(question="party secret", sql="SELECT * FROM party", tables=["party"],
                    object_id="party"),  # outside the grant -> must never surface
        ],
    )
    emb = FakeEmbedder()
    build_example_index(con, snap, emb)
    (qvec,) = emb.embed(["how many claims?"])
    got = _retrieve_examples(con, qvec, allowed={"claim"}, k=5, not_raw=frozenset())
    assert [e.object_id for e in got] == ["claim"]


def test_retrieve_examples_no_index_returns_empty(tmp_path, caplog):
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.semantic.retrieval import _retrieve_examples
    from mnemiq.store.bootstrap import init_store

    con = init_store(str(tmp_path / "s.duckdb"))  # no example table built
    (qvec,) = FakeEmbedder().embed(["q"])
    assert _retrieve_examples(con, qvec, allowed={"claim"}, k=5, not_raw=frozenset()) == []
    # This is the common, unremarkable state (examples were never built) -- unlike the width
    # mismatch below, it must NOT log a warning on every retrieve() call.
    assert caplog.text == ""


def test_retrieve_examples_width_mismatch_also_returns_empty_but_is_logged(tmp_path, caplog):
    """The second cause folded into the same degrade, but NOT the same silence (see the comment
    on _retrieve_examples): an example table built at one width, queried with a
    differently-sized embedder, raises duckdb.BinderException -- a different exception than the
    no-table case above (duckdb.CatalogException), and one _retrieve_examples now distinguishes
    by checking table existence explicitly first. Asserting only `== []` here would pass just as
    well if some unrelated exception were being swallowed silently; the log assertion is what
    pins this test to the width-mismatch branch specifically, not the generic catch-all."""
    import logging

    from mnemiq.contract import Example
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.semantic.retrieval import _retrieve_examples
    from mnemiq.semantic.store import build_example_index
    from mnemiq.store.bootstrap import init_store

    con = init_store(str(tmp_path / "s2.duckdb"))
    snap = Snapshot(
        version="v1", source_id="acme", created_at="t",
        columns=[Column(id="claim.n", object_id="claim", name="n")],
        examples=[Example(question="how many claims?", sql="SELECT count(*) FROM claim",
                          tables=["claim"], object_id="claim")],
    )
    build_example_index(con, snap, FakeEmbedder())  # 1536-wide
    (qvec,) = FakeEmbedder(dim=1024).embed(["q"])  # a differently-sized query vector
    with caplog.at_level(logging.WARNING):
        assert _retrieve_examples(con, qvec, allowed={"claim"}, k=5, not_raw=frozenset()) == []
    assert "example retrieval failed" in caplog.text


def test_resolve_concepts_covers_only_bound_columns_on_shown_cards():
    import duckdb

    from mnemiq.contract import CodeScheme, Column
    from mnemiq.semantic.ontology_index import OntologyIndex
    from mnemiq.semantic.retrieval import ResolvedConcept, _resolve_concepts

    con = duckdb.connect(":memory:")
    con.execute("""
        CREATE TABLE ontology_concept (source_id TEXT, scheme_id TEXT, notation TEXT,
                                       label TEXT, definition TEXT)
    """)
    con.execute("INSERT INTO ontology_concept VALUES "
                "('s','urn:icd10','E11','Type 2 diabetes mellitus',''),"
                "('s','urn:icd10','I10','Essential hypertension','')")

    columns = [
        Column(id="patient.icd10_cd", object_id="patient", name="icd10_cd",
               code_scheme=CodeScheme(id="urn:icd10", label="ICD-10-CM")),
        Column(id="hidden.icd10_cd", object_id="hidden", name="icd10_cd",
               code_scheme=CodeScheme(id="urn:icd10", label="ICD-10-CM")),
        Column(id="patient.x", object_id="patient", name="x"),
    ]
    got = _resolve_concepts("how many with type 2 diabetes", columns, {"patient"},
                            OntologyIndex(con), GrantSet(frozenset({"patient"})))

    assert ResolvedConcept("patient.icd10_cd", "ICD-10-CM", "E11",
                           "Type 2 diabetes mellitus") in got
    # a column on a table that was not retrieved is never resolved
    assert all(c.column_id == "patient.icd10_cd" for c in got)


# M149: retrieval sorted each ranking by score alone, so tables with tied scores came back in whatever order DuckDB
# returned them (on BEAVER, per call), and the same question could reach the generator with its cards in another
# order. Each test stores the same tied tables in both orders and needs the same packet from both.
class _Pointing:
    """A tiny embedder: a text naming `near` points along the first axis, as the question does; other text points
    elsewhere. `near=None` points everything the same way, so every table ties."""

    dim = 4

    def __init__(self, near: str | None = None) -> None:
        self._near = near

    def embed(self, texts: list[str]) -> list[list[float]]:
        def vector(text: str) -> list[float]:
            if self._near is None or "TABLE " not in text or f"TABLE {self._near}" in text:
                return [1.0, 0.0, 0.0, 0.0]
            return [0.6, 0.8, 0.0, 0.0]
        return [vector(t) for t in texts]


def _tied_snapshot(order: list[str]) -> Snapshot:
    """Tables whose cards differ only in a name of the same length, so BM25 scores them alike."""
    return Snapshot(
        version="v1", source_id="acme", created_at="2026-07-13T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="acme", object_id=t, source_object=t,
                                       binding_type="table") for t in order],
        columns=[Column(id=f"{t}.shared_col", object_id=t, name="shared_col", data_type="text") for t in order],
    )


def _order(tmp_path, order, question, embedder, k=24):
    con = init_store(str(tmp_path / f"{'-'.join(order)}.duckdb"))
    build_index(con, _tied_snapshot(order), embedder)
    packet = retrieve(con, question, _identity(), _StaticAuthz(*order), embedder, k=k, withheld=None)
    return [c.object_id for c in packet.cards]


def test_tables_tied_on_the_embedding_come_back_in_one_order_however_they_were_stored(tmp_path):
    # No lexical match, and every vector alike: only the cosine ranking runs, and every table ties in it.
    tables = ["zeta", "beta", "mid0"]
    first = _order(tmp_path, tables, "nothing in common", _Pointing())
    assert first == _order(tmp_path, tables[::-1], "nothing in common", _Pointing())
    assert first == sorted(tables)


def test_at_the_cut_a_tie_decides_which_tables_are_served_the_same_way_every_time(tmp_path):
    # Three tables tie and only two fit: the tie-break picks which two, not just their order.
    tables = ["zeta", "beta", "mid0"]
    first = _order(tmp_path, tables, "nothing in common", _Pointing(), k=2)
    assert first == _order(tmp_path, tables[::-1], "nothing in common", _Pointing(), k=2) == ["beta", "mid0"]


def test_tables_tied_on_bm25_come_back_in_one_order_however_they_were_stored(tmp_path):
    # Both cards match `shared_col` alike, while the embedding ranks zeta first: the BM25 tie decides between them.
    first = _order(tmp_path, ["zeta", "beta"], "shared_col", _Pointing(near="zeta"))
    assert first == _order(tmp_path, ["beta", "zeta"], "shared_col", _Pointing(near="zeta"))


def test_examples_tied_on_the_embedding_come_back_in_one_order_however_they_were_stored(tmp_path):
    # M149 again: the example ranking sorted by score alone, so tied examples could reach the generator in a different
    # order, or a different set at the k * 3 cut.
    from mnemiq.contract import Example
    from mnemiq.semantic.retrieval import _retrieve_examples
    from mnemiq.semantic.store import build_example_index

    def stored(order):
        con = init_store(str(tmp_path / f"{'-'.join(order)}.duckdb"))
        build_example_index(con, Snapshot(
            version="v1", source_id="acme", created_at="t",
            columns=[Column(id="claim.n", object_id="claim", name="n")],
            examples=[Example(question=q, sql=f"SELECT '{q}' FROM claim", tables=["claim"], object_id="claim")
                      for q in order]), _Pointing())
        (qvec,) = _Pointing().embed(["anything"])
        return [e.question for e in _retrieve_examples(con, qvec, allowed={"claim"}, k=5, not_raw=frozenset())]

    assert stored(["zeta case", "beta case"]) == stored(["beta case", "zeta case"]) == ["beta case", "zeta case"]


# M278: M149's tie-break holds for exact ties only. DuckDB sums BM25 in parallel, so cards that differ only in a name of
# the same length (a family of same-shaped tables) score a last bit apart from one execution to the next, the tie-break
# never applies, and which members make the cut changes per call. Found on Spider 2.0-Lite, where the same lexical query
# gave 16 different orders in 30 runs at 8 threads.
def _family_snapshot(names: list[str]) -> Snapshot:
    """Same-shaped tables: identical columns, names of one length, so BM25 scores them alike. The column names repeat
    words, so a card holds a term more than once and its score is a sum of several unequal parts: the case where the
    order of summation shows (with five plain names every part is equal and the scores tie exactly)."""
    cols = ["provider_provider_0", "taxonomy_notes_1", "code_specialty_2", "classification_taxonomy_3", "specialty_status_4"]
    return Snapshot(
        version="v1", source_id="acme", created_at="2026-11-23T00:00:00Z",
        source_bindings=[SourceBinding(id=f"sb:{t}", source_id="acme", object_id=t, source_object=t,
                                       binding_type="table") for t in names],
        columns=[Column(id=f"{t}.{c}", object_id=t, name=c, data_type="text") for t in names for c in cols],
    )


def test_a_table_family_ranks_in_one_order_on_every_call_when_duckdb_runs_in_parallel(tmp_path):
    names = [f"code_set_{n:03d}" for n in range(60)]
    con = init_store(str(tmp_path / "family.duckdb"))
    build_index(con, _family_snapshot(names), _Pointing())
    con.execute("SET threads TO 8")
    question = "provider taxonomy code classification specialty group description"
    orders = {tuple(c.object_id for c in retrieve(con, question, _identity(), _StaticAuthz(*names), _Pointing(),
                                                  k=24, withheld=None).cards)
              for _ in range(30)}
    assert len(orders) == 1
    # And it is the tie-break's order, not a fixed accident: equal cards come back by id.
    assert list(orders.pop()) == names[:24]

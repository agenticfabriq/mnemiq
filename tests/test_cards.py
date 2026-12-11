import re

import pytest

from mnemiq.contract import CodedValue, Column, Relationship, Snapshot, SourceBinding
from mnemiq.semantic.cards import build_cards


def _snapshot() -> Snapshot:
    return Snapshot(
        version="v1",
        source_id="acme",
        created_at="2026-07-13T00:00:00Z",
        source_bindings=[
            SourceBinding(
                id="sb:claim",
                source_id="acme",
                object_id="claim",
                source_object="claim",
                binding_type="table",
            ),
            SourceBinding(
                id="sb:party",
                source_id="acme",
                object_id="party",
                source_object="party",
                binding_type="table",
            ),
        ],
        columns=[
            Column(
                id="claim.claim_identifier",
                object_id="claim",
                name="claim_identifier",
                data_type="integer",
                semantic_type="identifier",
                description="A unique identifier for the claim.",
            ),
            Column(
                id="claim.status",
                object_id="claim",
                name="status",
                data_type="text",
                semantic_type="code",
                description="The claim's processing state.",
                coded_values=[CodedValue(code="S", meaning="suspended")],
            ),
            Column(id="party.name", object_id="party", name="name", data_type="text"),
        ],
        relationships=[
            Relationship(
                id="claim.party_identifier->party",
                from_="claim",
                to="party",
                cardinality="many_to_one",
            )
        ],
    )


def test_one_card_per_table():
    cards = build_cards(_snapshot())
    assert {c.object_id for c in cards} == {"claim", "party"}


def test_card_is_self_sufficient():
    card = next(c for c in build_cards(_snapshot()) if c.object_id == "claim")

    assert "claim" in card.text
    assert "claim_identifier" in card.text and "integer" in card.text
    assert "A unique identifier for the claim." in card.text
    # the coded vocabulary and its MEANING -- this is what makes the card searchable by intent
    assert "S = suspended" in card.text
    # joins belong on the card: the agent writes SQL from it
    assert "party" in card.text and "many_to_one" in card.text


def test_a_table_with_no_enrichment_still_gets_a_card():
    card = next(c for c in build_cards(_snapshot()) if c.object_id == "party")
    assert "party" in card.text and "name" in card.text


def test_an_entirely_null_column_warns_on_the_card():
    snapshot = Snapshot(
        version="v1",
        source_id="acme",
        created_at="2026-07-14T00:00:00Z",
        source_bindings=[
            SourceBinding(
                id="sb:fireclaim", source_id="acme", object_id="fireclaim",
                source_object="fireclaim", binding_type="table",
            )
        ],
        columns=[
            Column(
                id="fireclaim.claimnumber", object_id="fireclaim", name="claimnumber",
                data_type="text", description="The number of the claim.",
                row_count=820, distinct_count=0, null_count=820,
            ),
            Column(
                id="fireclaim.loss_ratio", object_id="fireclaim", name="loss_ratio",
                data_type="text", row_count=820, distinct_count=98, null_count=0,
            ),
        ],
    )
    (card,) = build_cards(snapshot)

    claimnumber_line = next(line for line in card.text.splitlines() if "claimnumber" in line)
    loss_line = next(line for line in card.text.splitlines() if "loss_ratio" in line)

    assert "ENTIRELY NULL" in claimnumber_line  # the warning outranks the description
    assert "ENTIRELY NULL" not in loss_line


def test_an_empty_table_does_not_false_alarm():
    # 0 rows means "no data yet", not "this column is a trap"
    snapshot = Snapshot(
        version="v1",
        source_id="acme",
        created_at="2026-07-14T00:00:00Z",
        source_bindings=[
            SourceBinding(
                id="sb:t", source_id="acme", object_id="t",
                source_object="t", binding_type="table",
            )
        ],
        columns=[
            Column(id="t.c", object_id="t", name="c", data_type="text",
                   row_count=0, distinct_count=0, null_count=0),
        ],
    )
    (card,) = build_cards(snapshot)
    assert "ENTIRELY NULL" not in card.text


def test_an_unprofiled_column_does_not_false_alarm():
    snapshot = Snapshot(
        version="v1",
        source_id="acme",
        created_at="2026-07-14T00:00:00Z",
        source_bindings=[
            SourceBinding(
                id="sb:t", source_id="acme", object_id="t",
                source_object="t", binding_type="table",
            )
        ],
        columns=[Column(id="t.c", object_id="t", name="c", data_type="text")],
    )
    (card,) = build_cards(snapshot)
    assert "ENTIRELY NULL" not in card.text


def test_a_relationship_with_differing_keys_renders_both_columns():
    snapshot = Snapshot(
        version="v1", source_id="s", created_at="2026-07-14T00:00:00Z",
        source_bindings=[SourceBinding(
            id="sb:child", source_id="s", object_id="child",
            source_object="child", binding_type="table")],
        columns=[Column(id="child.pid", object_id="child", name="pid", data_type="integer")],
        relationships=[Relationship.model_validate(
            {"id": "child.pid->parent", "from": "child", "to": "parent",
             "cardinality": "many_to_one", "join_keys": [{"left": "pid", "right": "id"}]})],
    )
    (card,) = build_cards(snapshot)
    assert "joins parent (many_to_one: pid = id)" in card.text


def test_render_facts_block():
    from mnemiq.contract import TableFacts
    from mnemiq.semantic.cards import render_facts_block

    tf = TableFacts(object_id="claim", grain="one row per claim",
                    gotchas=["amount stored as text; cast first"],
                    canonical_measures={"total_amount": "sum(amount)"},
                    default_time_column="created")
    block = render_facts_block(tf)
    assert "GRAIN: one row per claim" in block
    assert "GOTCHAS:" in block and "amount stored as text" in block
    assert "MEASURES: total_amount = sum(amount)" in block
    assert "DEFAULT TIME COLUMN: created" in block
    assert render_facts_block(TableFacts(object_id="x")) == ""  # empty facts -> empty block


def test_build_cards_stays_lean_facts_are_not_indexed():
    # facts must NOT enter build_cards -- the retrieval index is built from these, and facts
    # in the index perturbed top-k. They attach post-retrieval instead.
    from mnemiq.contract import Column, Snapshot, TableFacts
    from mnemiq.semantic.cards import build_cards

    snap = Snapshot(
        version="v1", source_id="acme", created_at="t",
        columns=[Column(id="claim.n", object_id="claim", name="n")],
        table_facts=[TableFacts(object_id="claim", grain="one row per claim")],
    )
    text = build_cards(snap)[0].text
    assert text.startswith("TABLE claim\nCOLUMNS:")
    assert "GRAIN" not in text  # facts stay out of the indexed card


def test_card_names_the_code_scheme():
    from mnemiq.contract import CodeScheme, CodedValue, Column, Snapshot
    from mnemiq.semantic.cards import build_cards

    snap = Snapshot(version="v", source_id="s", created_at="t", columns=[
        Column(id="patient.icd10_cd", object_id="patient", name="icd10_cd", data_type="text",
               code_scheme=CodeScheme(id="urn:icd10", label="ICD-10-CM"),
               coded_values=[CodedValue(code="E11", meaning="Type 2 diabetes", source="ontology")]),
    ])
    card = build_cards(snap)[0].text
    assert "ICD-10-CM" in card
    assert "E11 = Type 2 diabetes" in card


def test_ddl_style_renders_the_same_card_as_create_table():
    """`style="ddl"` exists because a DDL-trained generator reads shape, not only content.

    Measured: one such model scored 50.5% on mini-dev through a DDL-and-examples prompt
    and 35.7% on identical content through the TABLE/COLUMNS: form.
    """
    card = next(c for c in build_cards(_snapshot(), style="ddl") if c.object_id == "claim")

    assert card.text.startswith("CREATE TABLE claim (")
    assert card.text.rstrip().endswith(";") or "\n-- " in card.text
    assert "TABLE claim\nCOLUMNS:" not in card.text
    assert "claim_identifier integer" in card.text


def test_ddl_style_quotes_identifiers_that_need_it():
    """`Enrollment (K-12)` is a real mini-dev column: its NAME contains parentheses.

    The first version of this renderer parsed the prose card back apart and split on the
    first " (", which landed inside the name and produced `"Enrollment" K-12`.
    """
    snapshot = Snapshot(
        version="v1", source_id="acme", created_at="2026-07-13T00:00:00Z",
        source_bindings=[SourceBinding(
            id="sb:frpm", source_id="acme", object_id="frpm",
            source_object="frpm", binding_type="table")],
        columns=[
            Column(id="frpm.cdscode", object_id="frpm", name="cdscode", data_type="text"),
            Column(id="frpm.enr", object_id="frpm", name="Enrollment (K-12)",
                   data_type="real", description="K-12 enrollment count"),
        ],
    )
    text = build_cards(snapshot, style="ddl")[0].text

    assert '"Enrollment (K-12)" real' in text
    assert "cdscode text," in text          # bare lowercase stays unquoted
    assert '"Enrollment" K-12' not in text  # the parsing defect


def test_build_index_embeds_the_cards_form(tmp_path):
    """Top-k stays the form it was measured on, whatever the generator is handed.

    The first version of this guard asserted on `build_cards(_snapshot())` and never
    reached `build_index`: mutating that call to `style="ddl"` left it green, because
    `claim_identifier integer` still contains every substring the retrieval tests look
    for. Reading the stored card back is what makes the mutation fail.
    """
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.semantic.store import build_index
    from mnemiq.store.bootstrap import init_store

    con = init_store(str(tmp_path / "s.duckdb"))
    assert build_index(con, _snapshot(), FakeEmbedder()) == 2

    stored = [r[0] for r in con.execute("SELECT card FROM semantic_object").fetchall()]
    assert stored, "nothing indexed, so the assertions below prove nothing"
    for card in stored:
        assert card.startswith("TABLE ")
        assert "CREATE TABLE" not in card


# --- business names: what a company's own data dictionary calls a column -------------------------------------------

def _named_snapshot(**amount) -> Snapshot:
    """A claims table whose columns carry the names a company's dictionary gives them, here in Korean."""
    return Snapshot(
        version="v1", source_id="acme_insurance", created_at="2026-12-09T00:00:00Z",
        source_bindings=[SourceBinding(id="sb:claims", source_id="acme_insurance", object_id="claims",
                                       source_object="claims", binding_type="table")],
        columns=[
            Column(id="claims.claim_amount", object_id="claims", name="CLAIM_AMOUNT", data_type="NUMBER",
                   description="Amount claimed", **({"names": ["청구액", "Claim amount"]} | amount)),
            Column(id="claims.adjuster_code", object_id="claims", name="ADJUSTER_CODE", data_type="VARCHAR2",
                   names=["손해사정인코드"], description="The adjuster assigned to the claim"),
        ])


def test_a_columns_business_names_follow_its_type_on_the_card():
    text = build_cards(_named_snapshot())[0].text
    assert "- CLAIM_AMOUNT (NUMBER) [청구액, Claim amount] Amount claimed" in text.splitlines()


def test_a_masked_column_keeps_its_names_and_a_denied_one_shows_none():
    from mnemiq.sql.policy import AccessPolicy

    policy = AccessPolicy(masked={("claims", "CLAIM_AMOUNT")}, denied={("claims", "ADJUSTER_CODE")})
    text = build_cards(_named_snapshot(), policy=policy)[0].text
    line = next(line for line in text.splitlines() if "CLAIM_AMOUNT" in line)
    assert line.startswith("- CLAIM_AMOUNT (NUMBER) [청구액, Claim amount] MASKED")
    assert "Amount claimed" not in line  # a name, not anything read from the values
    ddl = build_cards(_named_snapshot(), policy=policy, style="ddl")[0].text
    assert "[청구액, Claim amount] MASKED" in ddl  # the same card, spelled as DDL
    for style in ("cards", "ddl", "bare"):
        withheld = build_cards(_named_snapshot(), policy=policy, style=style, dialect="duckdb")[0].text
        assert "손해사정인코드" not in withheld and "ADJUSTER_CODE" not in withheld, style


def test_the_ddl_form_carries_the_names_and_the_bare_form_does_not():
    from mnemiq.sql.policy import AccessPolicy

    assert "[청구액, Claim amount] Amount claimed" in build_cards(_named_snapshot(), style="ddl")[0].text
    for policy in (None, AccessPolicy(masked={("claims", "CLAIM_AMOUNT")})):
        bare = build_cards(_named_snapshot(), policy=policy, style="bare", dialect="duckdb")[0].text
        assert "청구액" not in bare and "손해사정인코드" not in bare


def test_a_blank_business_name_is_not_shown():
    text = build_cards(_named_snapshot(names=["", "  "]))[0].text
    assert "- CLAIM_AMOUNT (NUMBER) Amount claimed" in text.splitlines()
    text = build_cards(_named_snapshot(names=["", " 청구액 ", "  "]))[0].text
    assert "- CLAIM_AMOUNT (NUMBER) [청구액] Amount claimed" in text.splitlines()


def test_build_index_embeds_a_columns_business_names(tmp_path):
    """The indexed card is the identity-independent one (`build_cards` with no policy), so a question asked in the
    business's own words can find the table. A caller is served the card rendered with its policy instead."""
    from mnemiq.llm.embeddings import FakeEmbedder
    from mnemiq.semantic.store import build_index
    from mnemiq.store.bootstrap import init_store

    con = init_store(str(tmp_path / "s.duckdb"))
    assert build_index(con, _named_snapshot(), FakeEmbedder()) == 1
    (stored,) = [r[0] for r in con.execute("SELECT card FROM semantic_object").fetchall()]
    assert "[청구액, Claim amount]" in stored and "[손해사정인코드]" in stored


# A name as a dictionary may hold it: broken across lines, or spaced with a tab, a carriage return or a Unicode line or
# paragraph separator. Each run of such space is one space wherever the name is shown.
_BROKEN_NAMES = ["Claim\namount", "청구\u2028금액", "Gross\r\n\tclaim\u2029amount"]
_ONE_LINE = "[Claim amount, 청구 금액, Gross claim amount]"
# One line of `CREATE TABLE`: its opening, a column (its name and type, then any note as a comment), its close, or a
# comment line.
_DDL_LINE = re.compile(r'CREATE TABLE \w+ \(|    "?\w+"? \w+,?(  -- .*)?|\);|-- .*')


def test_a_business_name_broken_across_lines_is_shown_on_its_columns_line():
    from mnemiq.sql.policy import AccessPolicy

    for policy in (None, AccessPolicy(masked={("claims", "CLAIM_AMOUNT")})):
        snapshot = _named_snapshot(names=_BROKEN_NAMES)
        lines = build_cards(snapshot, policy=policy)[0].text.splitlines()
        assert lines[:2] == ["TABLE claims", "COLUMNS:"] and len(lines) == 4, lines
        amount = lines[2]
        assert amount.startswith(f"- CLAIM_AMOUNT (NUMBER) {_ONE_LINE} "), amount
        if policy is not None:
            assert amount.endswith("MASKED for this identity: do not select or filter on it.")
        assert snapshot.columns[0].names == _BROKEN_NAMES, "the certified names themselves are left as written"


def test_a_business_name_broken_across_lines_keeps_the_ddl_a_comment_after_each_column():
    from mnemiq.sql.policy import AccessPolicy

    for policy in (None, AccessPolicy(masked={("claims", "CLAIM_AMOUNT")})):
        ddl = build_cards(_named_snapshot(names=_BROKEN_NAMES), policy=policy, style="ddl")[0].text
        lines = ddl.splitlines()
        assert [line for line in lines if not _DDL_LINE.fullmatch(line)] == [], ddl
        amount = next(line for line in lines if line.startswith('    "CLAIM_AMOUNT" '))
        assert f"  -- {_ONE_LINE}" in amount or f"; {_ONE_LINE}" in amount, amount
        if policy is not None:
            assert amount.endswith(f"-- {_ONE_LINE} MASKED for this identity: do not select or filter on it.")


@pytest.mark.parametrize("brk", ["\n", "\r", "\r\n", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029",
                                 "\t", " \n  "])
def test_no_line_boundary_survives_in_a_shown_business_name(brk):
    """Every character `str.splitlines` breaks a line at, and a tab, is one space in the name as shown."""
    from mnemiq.semantic.cards import business_names

    column = Column(id="claims.claim_amount", object_id="claims", name="CLAIM_AMOUNT", names=[f" Claim{brk}amount "])
    assert business_names(column) == ["Claim amount"]

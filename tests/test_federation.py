import pytest

from mnemiq.config import SourceSpec
from mnemiq.contract import ApprovedCorrection, Column, Example, Snapshot, TableFacts
from mnemiq.semantic.federation import FederatedSnapshot, merge_snapshots, qualify_object_id


def test_qualify_object_id():
    assert qualify_object_id("pg", "person") == "pg.person"


def _snap(source_id, version, table):
    return Snapshot(
        version=version, source_id=source_id, created_at="t",
        columns=[Column(id=f"{table}.id", object_id=table, name="id")],
        table_facts=[TableFacts(object_id=table, grain="one row per id")],
        examples=[Example(question="q", sql=f"SELECT id FROM {table}",
                          tables=[table], object_id=table)],
    )


def test_merge_qualifies_object_ids_and_carries_registry():
    pairs = [
        (SourceSpec(id="a", kind="postgres", target="d", catalog="pg", schema="public"),
         _snap("a", "v1", "person")),
        (SourceSpec(id="b", kind="sqlite", target="f", catalog="ops", schema="main"),
         _snap("b", "v9", "orders")),
    ]
    fed = merge_snapshots(pairs)
    assert isinstance(fed, FederatedSnapshot) and isinstance(fed, Snapshot)
    assert fed.registry == {"pg": "public", "ops": "main"}
    assert {c.object_id for c in fed.columns} == {"pg.person", "ops.orders"}
    assert {tf.object_id for tf in fed.table_facts} == {"pg.person", "ops.orders"}
    ex = {e.object_id: e for e in fed.examples}
    assert ex["pg.person"].tables == ["pg.person"]  # example table refs qualified too
    assert fed.version.startswith("fed-")  # composite, deterministic
    assert merge_snapshots(pairs).version == fed.version  # stable across calls


@pytest.mark.parametrize("sql,named", [
    ("SELECT id FROM person", "SELECT id FROM pg.person"),
    ("SELECT person.id FROM person JOIN visit AS v ON v.id = person.id",
     "SELECT person.id FROM pg.person JOIN pg.visit AS v ON v.id = person.id"),
    ("WITH visit AS (SELECT id FROM visit) SELECT id FROM visit", "WITH visit AS (SELECT id FROM pg.visit) SELECT id FROM visit"),
    ("SELECT id FROM public.person", "SELECT id FROM pg.person"),
    ("SELECT id FROM person WHERE id IN (SELECT id FROM visit)",
     "SELECT id FROM pg.person WHERE id IN (SELECT id FROM pg.visit)"),
], ids=["one table", "an alias and a table's own name", "a CTE named as the table it reads", "with its schema", "in a subquery"])
def test_an_example_names_its_tables_as_a_federations_sql_must(sql, named):
    """Bare, the decider refuses it there: shown so, an example teaches the writer SQL that does not run."""
    from mnemiq.sql.decide import decide
    from mnemiq.sql.verdict import Approved

    of = {"question": "q", "tables": ["person", "visit"], "object_id": "person"}
    snapshot = _snap("a", "v1", "person").model_copy(update={
        "examples": [Example(sql=sql, source="certified", **of)],
        "corrections": [ApprovedCorrection(sql=sql, correction_id="fb-1", **of)]})
    fed = merge_snapshots([
        (SourceSpec(id="a", kind="postgres", target="d", catalog="pg", schema="public"), snapshot),
        (SourceSpec(id="b", kind="sqlite", target="f", catalog="ops", schema="main"), _snap("b", "v9", "orders"))])
    assert [(e.sql, e.source) for e in fed.examples if e.object_id == "pg.person"] == [(named, "certified")]
    (mine,) = fed.corrections
    assert (mine.sql, mine.correction_id, mine.object_id, mine.tables) == (named, "fb-1", "pg.person", ["pg.person", "pg.visit"])
    visible = {"pg.person": {"id"}, "pg.visit": {"id"}}
    assert not isinstance(decide(sql, visible, registry=fed.registry), Approved), "the control"
    assert isinstance(decide(named, visible, registry=fed.registry), Approved)


def test_an_example_enrichment_wrote_is_merged_as_it_was():
    """An index built before holds its question and SQL as they were, and one that does not match is not shown."""
    fed = merge_snapshots([(SourceSpec(id="a", kind="postgres", target="d", catalog="pg", schema="public"),
                            _snap("a", "v1", "person"))])
    assert [(e.sql, e.tables) for e in fed.examples] == [("SELECT id FROM person", ["pg.person"])]


def test_an_example_whose_tables_cannot_be_named_so_is_left_out_and_said_once(caplog):
    of = {"sql": "SELECT FROM WHERE (", "tables": ["person"], "object_id": "person"}
    snapshot = _snap("a", "left-out", "person").model_copy(update={
        "examples": [Example(question="Who?", source="certified", **of)],
        "corrections": [ApprovedCorrection(question="q", correction_id="fb-1", **of)]})
    pairs = [(SourceSpec(id="a", kind="postgres", target="d", catalog="pg", schema="public"), snapshot)]
    for _check_for_a_newer_snapshot in range(3):
        fed = merge_snapshots(pairs)
        assert fed.examples == fed.corrections == [] and fed.columns
    assert [("certified one reading person" in line, "fb-1" in line) for line in caplog.messages] == [(True, False), (False, True)]
    assert "Who?" not in caplog.text, "a question can name a person"

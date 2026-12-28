"""A lookup names a key column's codes from the parent row each one points to. Across a key of several columns that row
is found by all of them, and one of them names its codes only where each code has one label, whatever the others hold.
Where it does not, the operator's dictionary can still name them, and a code nothing names is not kept.

The sources are SQLite, read by the real profiling and grounding.
"""

from __future__ import annotations

import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.contract import CodedValue, JoinKey, Relationship
from mnemiq.enrichment.accumulate import ground_across_subsets
from mnemiq.enrichment.dictionary import ColumnEntry, DataDictionary
from mnemiq.enrichment.grounding import apply_dictionary, ground_codes
from mnemiq.enrichment.observed import settle_observed_values
from mnemiq.enrichment.pipeline import enrich_structural
from mnemiq.semantic.cards import build_cards

CLAIM = """
CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, owner INTEGER,
                    FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id));
"""
# A desk's id is its tenant's own: both tenants have a desk 1 and a desk 2.
DESK = "CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));" + CLAIM
SHARED_IDS = DESK + "INSERT INTO desk VALUES (1, 1, 'North'), (1, 2, 'South'), (2, 1, 'Zebra'), (2, 2, 'Yak');"
TENANT_1 = "INSERT INTO claim VALUES (1, 1, 1), (2, 1, 2), (3, 1, 1);"
BOTH_TENANTS = "INSERT INTO claim VALUES (1, 1, 1), (2, 1, 2), (3, 2, 1), (4, 2, 2);"


def _source(tmp_path, script: str) -> SQLiteAdapter:
    path = tmp_path / "acme.sqlite"
    con = sqlite3.connect(path)
    con.executescript(script)
    con.commit()
    con.close()
    return SQLiteAdapter(str(path))


def _profiled(adapter):
    return enrich_structural(adapter, "acme")


def _names(snapshot, column_id: str) -> dict[str, str | None]:
    column = next(c for c in snapshot.columns if c.id == column_id)
    assert {v.source for v in column.coded_values} <= {"lookup", "dictionary"}
    return {v.code: v.meaning for v in column.coded_values}


# Both ways enrichment reads a lookup's names, each to its end: the dictionary laid, and what was read settled.
def _one_run(adapter, snapshot, dictionary=None):
    return settle_observed_values(ground_codes(adapter, snapshot, dictionary), {})


def _added(adapter, snapshot, dictionary=None):
    read = ground_across_subsets(adapter, snapshot)
    return settle_observed_values(apply_dictionary(read, dictionary) if dictionary else read, {})


both = pytest.mark.parametrize("ground", [_one_run, _added], ids=["one run", "--add"])


def _dictionary(**columns: dict[str, str]) -> DataDictionary:
    return DataDictionary(columns={f"claim.{name}": ColumnEntry(codes=codes) for name, codes in columns.items()})


@both
@pytest.mark.parametrize("claims", [TENANT_1, BOTH_TENANTS], ids=["claims of one tenant", "of both"])
def test_a_code_that_names_a_desk_of_each_tenant_is_not_named(tmp_path, ground, claims):
    adapter = _source(tmp_path, SHARED_IDS + claims)
    out = ground(adapter, _profiled(adapter))
    joined, = out.relationships
    assert [(k.left, k.right) for k in joined.join_keys] == [("tenant", "tenant"), ("owner", "id")], "the control"
    assert _names(out, "claim.owner") == {}
    assert _names(out, "claim.tenant") == {}, "a tenant has two desks: neither says what the tenant is"
    cards = "\n".join(card.text for card in build_cards(out))
    assert "claim" in cards, "the control"
    assert not [title for title in ("North", "South", "Zebra", "Yak") if title in cards]


@both
def test_ids_no_two_tenants_share_are_named(tmp_path, ground):
    adapter = _source(tmp_path, DESK + """
        INSERT INTO desk VALUES (1, 1, 'North'), (1, 2, 'South'), (2, 3, 'Zebra'), (2, 4, 'Yak');
        INSERT INTO claim VALUES (1, 1, 1), (2, 1, 2), (3, 2, 3);
    """)
    out = ground(adapter, _profiled(adapter))
    assert _names(out, "claim.owner") == {"1": "North", "2": "South", "3": "Zebra"}, "4 is no claim's"
    assert _names(out, "claim.tenant") == {}


@both
def test_a_code_every_tenant_calls_the_same_is_named(tmp_path, ground):
    # A list each tenant keeps a copy of.
    adapter = _source(tmp_path, DESK + """
        INSERT INTO desk VALUES (1, 1, 'Open'), (1, 2, 'Closed'), (2, 1, 'Open'), (2, 2, 'Closed');
    """ + BOTH_TENANTS)
    out = ground(adapter, _profiled(adapter))
    assert _names(out, "claim.owner") == {"1": "Open", "2": "Closed"}
    assert _names(out, "claim.tenant") == {}


@both
def test_one_code_with_two_labels_leaves_the_whole_column_unnamed(tmp_path, ground):
    # 3 is tenant 2's alone. Naming it beside a bare 1 would say 1 has no name, where it has two.
    adapter = _source(tmp_path, DESK + """
        INSERT INTO desk VALUES (1, 1, 'North'), (2, 1, 'Zebra'), (2, 3, 'Yak');
        INSERT INTO claim VALUES (1, 1, 1), (2, 2, 3);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {}


@both
def test_a_claim_whose_desk_is_missing_is_not_named_after_another_tenants(tmp_path, ground):
    # SQLite enforces no key unless asked: tenant 1 has no desk 1, and tenant 2 has.
    adapter = _source(tmp_path, DESK + """
        INSERT INTO desk VALUES (2, 1, 'Zebra'), (1, 2, 'South');
        INSERT INTO claim VALUES (1, 1, 1), (2, 1, 2);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {"2": "South"}


@both
@pytest.mark.parametrize("desks", ["(1, 1, NULL), (2, 1, 'Zebra')", "(1, 1, 'North'), (2, 1, NULL)"],
                         ids=["its own desk", "the other tenant's"])
def test_a_desk_with_no_title_is_another_label(tmp_path, ground, desks):
    adapter = _source(tmp_path, DESK + f"""
        INSERT INTO desk VALUES {desks};
        INSERT INTO claim VALUES (1, 1, 1);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {}


@both
def test_a_desk_no_tenant_titles_leaves_its_code_out_and_the_others_named(tmp_path, ground):
    adapter = _source(tmp_path, DESK + """
        INSERT INTO desk VALUES (1, 1, 'North'), (1, 2, NULL), (2, 2, NULL);
        INSERT INTO claim VALUES (1, 1, 1), (2, 1, 2);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {"1": "North"}


@both
def test_an_id_two_tenants_share_that_no_claim_holds_changes_nothing(tmp_path, ground):
    adapter = _source(tmp_path, DESK + """
        INSERT INTO desk VALUES (1, 1, 'North'), (1, 9, 'South'), (2, 9, 'Zebra');
        INSERT INTO claim VALUES (1, 1, 1);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {"1": "North"}


@both
def test_a_parent_with_no_label_leaves_its_code_out(tmp_path, ground):
    adapter = _source(tmp_path, """
        CREATE TABLE language (language_id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE film (film_id INTEGER PRIMARY KEY, language_id INTEGER REFERENCES language(language_id));
        INSERT INTO language VALUES (1, 'English'), (2, NULL), (3, '');
        INSERT INTO film VALUES (1, 1), (2, 2), (3, 3);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "film.language_id") == {"1": "English"}


@both
def test_a_column_of_the_key_is_not_its_label(tmp_path, ground):
    # `tenant_name` says whose desk it is, not which.
    script = """
        CREATE TABLE desk (tenant_name TEXT, id INTEGER{label}, PRIMARY KEY (tenant_name, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant_name TEXT, owner INTEGER,
                            FOREIGN KEY (tenant_name, owner) REFERENCES desk(tenant_name, id));
        INSERT INTO desk VALUES ('Acme', 1{first}), ('Acme', 2{second});
        INSERT INTO claim VALUES (1, 'Acme', 1), (2, 'Acme', 2);
    """
    (tmp_path / "bare").mkdir()
    bare = _source(tmp_path / "bare", script.format(label="", first="", second=""))
    assert _names(ground(bare, _profiled(bare)), "claim.owner") == {}
    titled = _source(tmp_path, script.format(label=", title TEXT", first=", 'North'", second=", 'South'"))
    assert _names(ground(titled, _profiled(titled)), "claim.owner") == {"1": "North", "2": "South"}


@both
def test_a_column_with_a_join_of_its_own_takes_no_name_from_another(tmp_path, ground):
    # Its own join gives none, the tenant's table having two labels. Each tenant has one desk, so its title would pass.
    adapter = _source(tmp_path, """
        CREATE TABLE tenant (id INTEGER PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER REFERENCES tenant(id), owner INTEGER,
                            FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id));
        INSERT INTO tenant VALUES (1, 'Acme', 'a'), (2, 'Globex', 'b');
        INSERT INTO desk VALUES (1, 1, 'North'), (2, 2, 'Zebra');
        INSERT INTO claim VALUES (1, 1, 1), (2, 2, 2);
    """)
    out = ground(adapter, _profiled(adapter), _dictionary(tenant={"2": "Globex"}))
    assert _names(out, "claim.tenant") == {"2": "Globex"}
    assert _names(out, "claim.owner") == {"1": "North", "2": "Zebra"}


@both
@pytest.mark.parametrize("first", ["tenant", "desk"])
def test_a_join_on_one_column_names_it_before_a_key_of_several_does(tmp_path, ground, first):
    # Each tenant has one desk, so its title would pass for the tenant's own.
    keys = {"tenant": "FOREIGN KEY (tenant) REFERENCES tenant(id)",
            "desk": "FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id)"}
    ordered = [keys.pop(first), *keys.values()]
    adapter = _source(tmp_path, f"""
        CREATE TABLE tenant (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, owner INTEGER, {', '.join(ordered)});
        INSERT INTO tenant VALUES (1, 'Acme'), (2, 'Globex');
        INSERT INTO desk VALUES (1, 1, 'North'), (2, 2, 'Zebra');
        INSERT INTO claim VALUES (1, 1, 1), (2, 2, 2);
    """)
    out = ground(adapter, _profiled(adapter))
    assert len(out.relationships) == 2, "the control"
    assert _names(out, "claim.tenant") == {"1": "Acme", "2": "Globex"}
    assert _names(out, "claim.owner") == {"1": "North", "2": "Zebra"}


@both
def test_a_join_on_a_column_its_parent_repeats_names_nothing(tmp_path, ground):
    # A join the source does not declare, on part of the parent's key: a record or a metrics file can hold one.
    adapter = _source(tmp_path, """
        CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, owner_id INTEGER);
        INSERT INTO desk VALUES (1, 1, 'North'), (2, 1, 'Zebra');
        INSERT INTO claim VALUES (1, 1), (2, 1);
    """)
    profiled = _profiled(adapter)
    assert profiled.relationships == [], "the control"
    joined = Relationship(id="claim-desk", from_="claim", to="desk", cardinality="many_to_one",
                          join_keys=[JoinKey(left="owner_id", right="id")])
    assert _names(ground(adapter, profiled.model_copy(update={"relationships": [joined]})), "claim.owner_id") == {}


def test_add_takes_out_the_names_an_earlier_run_read_on_one_column_of_the_key(tmp_path):
    adapter = _source(tmp_path, SHARED_IDS + TENANT_1)
    profiled = _profiled(adapter)
    stored = profiled.model_copy(update={"columns": [
        column.model_copy(update={"coded_values": [
            CodedValue(code="1", meaning="Zebra", source="lookup", read_from="desk.title"),
            CodedValue(code="2", meaning="Yak", source="lookup", read_from="desk.title")]})
        if column.id == "claim.owner" else column for column in profiled.columns]})
    assert _names(stored, "claim.owner") == {"1": "Zebra", "2": "Yak"}, "the control"
    assert _names(_added(adapter, stored), "claim.owner") == {}


# --- the operator's dictionary ---------------------------------------------------------------------------------------


@both
def test_the_dictionary_names_the_codes_no_lookup_can(tmp_path, ground):
    adapter = _source(tmp_path, SHARED_IDS + BOTH_TENANTS)
    out = ground(adapter, _profiled(adapter), _dictionary(tenant={"1": "Acme", "2": "Globex"}, owner={"1": "First"}))
    assert _names(out, "claim.tenant") == {"1": "Acme", "2": "Globex"}
    assert _names(out, "claim.owner") == {"1": "First"}, "2 has no name, so it is not kept"
    assert {v.source for c in out.columns if c.object_id == "claim" for v in c.coded_values} == {"dictionary"}


@both
@pytest.mark.parametrize("parent,dictionary", [
    ("(tenant_name TEXT, id INTEGER, PRIMARY KEY (tenant_name, id))", {"1": "First"}),
    ("(tenant_name TEXT, id INTEGER, title TEXT, PRIMARY KEY (tenant_name, id))", {"1": "First"}),
], ids=["no label but a column of the key", "a desk without its title"])
def test_the_dictionary_names_a_code_whose_parent_has_no_label(tmp_path, ground, parent, dictionary):
    adapter = _source(tmp_path, f"""
        CREATE TABLE desk {parent};
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant_name TEXT, owner INTEGER,
                            FOREIGN KEY (tenant_name, owner) REFERENCES desk(tenant_name, id));
        INSERT INTO desk (tenant_name, id) VALUES ('Acme', 1), ('Acme', 2);
        INSERT INTO claim VALUES (1, 'Acme', 1), (2, 'Acme', 2);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {}
    assert _names(ground(adapter, _profiled(adapter), _dictionary(owner=dictionary)), "claim.owner") == dictionary


def test_a_lookup_with_no_name_takes_the_place_of_no_code_the_column_holds(tmp_path):
    # Its own codes, one of them named by its sibling, and a join that names neither.
    adapter = _source(tmp_path, """
        CREATE TABLE desk (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, status TEXT, status_name TEXT);
        INSERT INTO desk VALUES (1, 'A', 'North'), (2, 'A', 'Zebra'), (1, 'B', 'South');
        INSERT INTO claim VALUES (1, 1, 'A', 'Active'), (2, 1, 'B', 'Blocked'), (3, 1, 'A', 'Active');
    """)
    joined = Relationship(id="claim-desk", from_="claim", to="desk", cardinality="many_to_one", join_keys=[
        JoinKey(left="tenant", right="tenant"), JoinKey(left="status", right="code")])
    for sibling, meanings in ((True, {"A": "Active", "B": "Blocked"}), (False, {"A": None, "B": None})):
        profiled = _profiled(adapter)
        columns = [c for c in profiled.columns if sibling or c.name != "status_name"]
        out = _one_run(adapter, profiled.model_copy(update={"relationships": [joined], "columns": columns}))
        status = next(c for c in out.columns if c.id == "claim.status")
        assert {v.code: v.meaning for v in status.coded_values} == meanings


def test_nor_of_one_its_sibling_named_since_the_profile_was_read(tmp_path):
    adapter = _source(tmp_path, """
        CREATE TABLE desk (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, status TEXT, status_name TEXT);
        INSERT INTO desk VALUES (1, 'A', 'North'), (2, 'A', 'Zebra'), (1, 'B', 'South');
        INSERT INTO claim VALUES (1, 1, 'A', 'Active'), (2, 1, 'A', 'Active');
    """)
    profiled = _profiled(adapter)
    con = sqlite3.connect(tmp_path / "acme.sqlite")
    con.execute("INSERT INTO claim VALUES (3, 1, 'B', 'Blocked')")
    con.commit()
    con.close()
    joined = Relationship(id="claim-desk", from_="claim", to="desk", cardinality="many_to_one", join_keys=[
        JoinKey(left="tenant", right="tenant"), JoinKey(left="status", right="code")])
    status = next(c for c in _one_run(adapter, profiled.model_copy(update={"relationships": [joined]})).columns
                  if c.id == "claim.status")
    assert {v.code: v.meaning for v in status.coded_values} == {"A": "Active", "B": "Blocked"}


@pytest.mark.parametrize("first", ["a", "b"])
@both
def test_the_dictionary_names_the_codes_each_of_two_joins_finds(tmp_path, ground, first):
    # `x` meets only the first list and `y` only the second: a claim points to one of them, and neither has titles.
    keys = {"a": "FOREIGN KEY (in_a, code) REFERENCES list_a(tenant, code)",
            "b": "FOREIGN KEY (in_b, code) REFERENCES list_b(tenant, code)"}
    ordered = [keys.pop(first), *keys.values()]
    adapter = _source(tmp_path, f"""
        CREATE TABLE list_a (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE list_b (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, in_a INTEGER, in_b INTEGER, code TEXT, {', '.join(ordered)});
        INSERT INTO list_a VALUES (1, 'x', NULL);
        INSERT INTO list_b VALUES (1, 'y', NULL);
        INSERT INTO claim VALUES (1, 1, NULL, 'x'), (2, NULL, 1, 'y');
    """)
    out = ground(adapter, _profiled(adapter), _dictionary(code={"x": "Ex", "y": "Why"}))
    assert _names(out, "claim.code") == {"x": "Ex", "y": "Why"}


# --- what else the join is ------------------------------------------------------------------------------------------


@both
def test_a_join_laid_after_the_read_takes_its_column_from_another(tmp_path, ground):
    # A metrics file or a record can give `tenant` a join of its own, after its names were read across the desk's.
    adapter = _source(tmp_path, """
        CREATE TABLE tenant (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE desk (tenant INTEGER, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, owner INTEGER,
                            FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id));
        INSERT INTO tenant VALUES (1, 'Acme'), (2, 'Globex');
        INSERT INTO desk VALUES (1, 1, 'North'), (2, 2, 'Zebra');
        INSERT INTO claim VALUES (1, 1, 1), (2, 2, 2);
    """)
    read = ground(adapter, _profiled(adapter))
    assert _names(read, "claim.tenant") == {"1": "North", "2": "Zebra"}, "the control: each tenant has one desk"
    # Its table, however the join spells its column, and the desk's by the same column, which names it no other way.
    for to, right, left, kept in (("tenant", "id", "tenant", {}), ("tenant", "id", "TENANT", {}),
                                  ("desk", "tenant", "tenant", {"1": "North", "2": "Zebra"})):
        own = Relationship(id="claim-tenant", from_="claim", to=to, cardinality="many_to_one",
                           join_keys=[JoinKey(left=left, right=right)])
        out = settle_observed_values(read.model_copy(update={"relationships": [*read.relationships, own]}), {})
        assert _names(out, "claim.tenant") == kept, (to, right, left)
        assert _names(out, "claim.owner") == {"1": "North", "2": "Zebra"}


# A desk is known by its id alone, and by two of its columns: its tenant and its id or its number, or its title and id.
OWN_AND_SHARED = """
    CREATE TABLE desk (id INTEGER PRIMARY KEY, tenant INTEGER, num INTEGER, title TEXT,
                       UNIQUE (tenant, id), UNIQUE (tenant, num), UNIQUE (title, id));
    CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, desk_title TEXT, owner INTEGER REFERENCES desk(id),
                        FOREIGN KEY {by});
    INSERT INTO desk VALUES (1, 1, 1, 'North'), (2, 2, 2, 'Zebra');
    INSERT INTO claim VALUES (1, 1, 'North', 1), (2, 2, 'Zebra', 2);
"""
SHARED = pytest.mark.parametrize("by", [
    "(tenant, owner) REFERENCES desk(tenant, id)", "(tenant, owner) REFERENCES desk(tenant, num)",
    "(desk_title, owner) REFERENCES desk(title, id)"], ids=["tenant and id", "tenant and number", "title and id"])


@both
@SHARED
def test_a_name_read_across_its_own_join_stays_beside_another_to_the_same_table(tmp_path, ground, by):
    adapter = _source(tmp_path, OWN_AND_SHARED.format(by=by))
    out = ground(adapter, _profiled(adapter))
    assert sorted(len(r.join_keys) for r in out.relationships) == [1, 2], "the control"
    assert _names(out, "claim.owner") == {"1": "North", "2": "Zebra"}


@SHARED
@pytest.mark.parametrize("unread", ["own", "shared", "both"])
def test_and_stays_where_either_goes_unread(tmp_path, unread, by):
    class Unanswering(SQLiteAdapter):
        def execute(self, sql, timeout_s=None):
            if 'JOIN "desk" u' in sql and unread in ("both", "shared" if " AND u." in sql else "own"):
                raise RuntimeError("no answer")
            return super().execute(sql, timeout_s)

    adapter = _source(tmp_path, OWN_AND_SHARED.format(by=by))
    first = _one_run(adapter, _profiled(adapter))
    con = sqlite3.connect(tmp_path / "acme.sqlite")
    con.execute("UPDATE desk SET title = 'East' WHERE id = 1")
    con.commit()
    con.close()
    after = _added(Unanswering(str(tmp_path / "acme.sqlite")), first)
    # Read again across its own join where that is answered, whatever becomes of the other, which names it nothing.
    assert _names(after, "claim.owner") == {"1": "East" if unread == "shared" else "North", "2": "Zebra"}


def test_a_name_from_beside_the_column_is_no_joins_to_take(tmp_path):
    # `status` is named by its sibling. Its table's rows point to one another by it, and it has a join of its own.
    adapter = _source(tmp_path, """
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, status TEXT, status_name TEXT);
        CREATE TABLE status (code TEXT PRIMARY KEY, rank INTEGER);
        INSERT INTO claim VALUES (1, 1, 'A', 'Active'), (2, 1, 'B', 'Blocked'), (3, 1, 'A', 'Active');
        INSERT INTO status VALUES ('A', 1), ('B', 2);
    """)
    read = _one_run(adapter, _profiled(adapter))
    joins = [Relationship(id="own", from_="claim", to="status", cardinality="many_to_one",
                          join_keys=[JoinKey(left="status", right="code")]),
             Relationship(id="self", from_="claim", to="claim", cardinality="many_to_many",
                          join_keys=[JoinKey(left="tenant", right="tenant"), JoinKey(left="status", right="status")])]
    out = settle_observed_values(read.model_copy(update={"relationships": joins}), {})
    status = next(c for c in out.columns if c.id == "claim.status")
    assert [(v.code, v.meaning, v.source) for v in status.coded_values] == [
        ("A", "Active", "correlated"), ("B", "Blocked", "correlated")]


@both
def test_a_column_of_the_key_spelled_another_way_is_not_its_label(tmp_path, ground):
    # SQLite reports a key's parent column as the reference spells it.
    adapter = _source(tmp_path, """
        CREATE TABLE desk (Tenant_Name TEXT, id INTEGER, PRIMARY KEY (Tenant_Name, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant_name TEXT, owner INTEGER,
                            FOREIGN KEY (tenant_name, owner) REFERENCES desk(TENANT_NAME, id));
        INSERT INTO desk VALUES ('Acme', 1), ('Acme', 2);
        INSERT INTO claim VALUES (1, 'Acme', 1), (2, 'Acme', 2);
    """)
    profiled = _profiled(adapter)
    assert [k.right for r in profiled.relationships for k in r.join_keys] == ["TENANT_NAME", "id"], "the control"
    assert _names(ground(adapter, profiled), "claim.owner") == {}


@both
def test_nor_is_the_one_column_a_key_has(tmp_path, ground):
    adapter = _source(tmp_path, """
        CREATE TABLE tenant (Name TEXT PRIMARY KEY);
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant TEXT REFERENCES tenant(NAME));
        INSERT INTO tenant VALUES ('Acme'), ('Globex');
        INSERT INTO claim VALUES (1, 'Acme'), (2, 'Globex');
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.tenant") == {}


@both
def test_the_key_is_compared_as_its_parent_compares_it(tmp_path, ground):
    # What SQLite asks of a reference: the parent column's collation, not the child's.
    adapter = _source(tmp_path, """
        PRAGMA foreign_keys = ON;
        CREATE TABLE desk (tenant TEXT COLLATE NOCASE, id INTEGER, title TEXT, PRIMARY KEY (tenant, id));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant TEXT, owner INTEGER,
                            FOREIGN KEY (tenant, owner) REFERENCES desk(tenant, id));
        INSERT INTO desk VALUES ('Acme', 1, 'North'), ('Acme', 2, 'South');
        INSERT INTO claim VALUES (1, 'ACME', 1), (2, 'acme', 2);
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.owner") == {"1": "North", "2": "South"}


@both
@pytest.mark.parametrize("claims", ["(1, 1, 'A'), (2, 1, 'a')", "(1, 1, 'a'), (2, 1, 'A')"], ids=["A first", "a first"])
def test_codes_the_parent_holds_apart_are_each_asked_for(tmp_path, ground, claims):
    # The child takes `A` and `a` for one value. The parent does not, and `a` is a code of each tenant.
    adapter = _source(tmp_path, f"""
        CREATE TABLE desk (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, code TEXT COLLATE NOCASE,
                            FOREIGN KEY (tenant, code) REFERENCES desk(tenant, code));
        INSERT INTO desk VALUES (1, 'A', 'North'), (1, 'a', 'South'), (2, 'a', 'Zebra');
        INSERT INTO claim VALUES {claims};
    """)
    assert _names(ground(adapter, _profiled(adapter)), "claim.code") == {}


@both
@pytest.mark.parametrize("spelled", ["Tenant_Name, Desk_Name", "TENANT_NAME, DESK_NAME"], ids=["alike", "another way"])
def test_the_dictionary_names_a_key_of_two_labels_however_it_is_spelled(tmp_path, ground, spelled):
    adapter = _source(tmp_path, f"""
        CREATE TABLE desk (Tenant_Name TEXT, Desk_Name TEXT, PRIMARY KEY (Tenant_Name, Desk_Name));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant TEXT, desk TEXT,
                            FOREIGN KEY (tenant, desk) REFERENCES desk({spelled}));
        INSERT INTO desk VALUES ('Acme', 'N'), ('Acme', 'S');
        INSERT INTO claim VALUES (1, 'Acme', 'N'), (2, 'Acme', 'S');
    """)
    assert _names(ground(adapter, _profiled(adapter), _dictionary(desk={"N": "North"})), "claim.desk") == {"N": "North"}


@pytest.mark.parametrize("fails,left", [("SELECT DISTINCT u.", {}), ("HAVING", {"1": "Zebra", "2": "Yak"})],
                         ids=["the codes, once two labels were found", "whether a code has two"])
def test_a_name_ruled_out_does_not_come_back_where_the_codes_go_unread(tmp_path, fails, left):
    class Unanswering(SQLiteAdapter):
        def execute(self, sql, timeout_s=None):
            if fails in sql:
                raise RuntimeError("no answer")
            return super().execute(sql, timeout_s)

    adapter = _source(tmp_path, SHARED_IDS + TENANT_1)
    stored = _profiled(adapter)
    stored = stored.model_copy(update={"columns": [
        column.model_copy(update={"coded_values": [
            CodedValue(code="1", meaning="Zebra", source="lookup", read_from="desk.title"),
            CodedValue(code="2", meaning="Yak", source="lookup", read_from="desk.title")]})
        if column.id == "claim.owner" else column for column in stored.columns]})
    out = _added(Unanswering(str(tmp_path / "acme.sqlite")), stored)
    assert _names(out, "claim.owner") == left, "where nothing was learnt, nothing is known to have changed"


@pytest.mark.parametrize("spelled", ["code", "CODE"])
def test_nor_where_another_join_to_the_same_titles_goes_unread(tmp_path, spelled):
    # `x` is a desk of each tenant, read across the first key; the second leads to the same titles and is not answered.
    script = f"""
        CREATE TABLE desk (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, was INTEGER, code TEXT,
                            FOREIGN KEY (tenant, code) REFERENCES desk(tenant, {spelled}),
                            FOREIGN KEY (was, code) REFERENCES desk(tenant, code));
        INSERT INTO desk VALUES (1, 'x', 'First'), (2, 'x', 'Zebra');
        INSERT INTO claim VALUES (1, 1, 1, 'x');
    """
    asked = []

    class Unanswering(SQLiteAdapter):
        def execute(self, sql, timeout_s=None):
            if "HAVING" in sql and '"code" in' in sql.lower():
                asked.append(sql)
                if len(asked) == 2:
                    raise RuntimeError("no answer")
            return super().execute(sql, timeout_s)

    adapter = _source(tmp_path, script)
    stored = _profiled(adapter)
    stored = stored.model_copy(update={"columns": [
        column.model_copy(update={"coded_values": [
            CodedValue(code="x", meaning="First", source="lookup", read_from="desk.title")]})
        if column.id == "claim.code" else column for column in stored.columns]})
    assert _names(_added(Unanswering(str(tmp_path / "acme.sqlite")), stored), "claim.code") == {}
    assert len(asked) == 2, "the control"
    asked.clear()
    named = _added(Unanswering(str(tmp_path / "acme.sqlite")), stored, _dictionary(code={"x": "Ex"}))
    assert _names(named, "claim.code") == {"x": "Ex"}


@pytest.mark.parametrize("ruling", ["(tenant, code) REFERENCES desk(tenant, code)", "(title, code) REFERENCES desk(title, code)"],
                         ids=["a code of two titles", "the title in the key"])
def test_a_name_stays_where_only_a_join_by_other_columns_ruled_it_out(tmp_path, ruling):
    # Read across `alt`, each code has one title. That join goes unread, and what another finds says nothing of it.
    adapter = _source(tmp_path, f"""
        CREATE TABLE desk (tenant INTEGER, code TEXT, alt TEXT, title TEXT, PRIMARY KEY (tenant, code),
                           UNIQUE (tenant, alt), UNIQUE (title, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, tenant INTEGER, title TEXT, code TEXT,
                            FOREIGN KEY (tenant, code) REFERENCES desk(tenant, alt), FOREIGN KEY {ruling});
        INSERT INTO desk VALUES (1, 'x', 'x', 'North'), (2, 'x', 'y', 'Zebra');
        INSERT INTO claim VALUES (1, 1, 'North', 'x');
    """)

    class Unanswering(SQLiteAdapter):
        def execute(self, sql, timeout_s=None):
            if 'u."alt"' in sql:
                raise RuntimeError("no answer")
            return super().execute(sql, timeout_s)

    first = _one_run(adapter, _profiled(adapter))
    assert _names(first, "claim.code") == {"x": "North"}, "the control"
    assert _names(_added(Unanswering(str(tmp_path / "acme.sqlite")), first), "claim.code") == {"x": "North"}


def test_a_code_one_join_finds_reaches_the_dictionary_beside_a_name_kept_from_another(tmp_path):
    # `y` is found across the second list, which has no titles; the first, which named `x`, is not answered.
    adapter = _source(tmp_path, """
        CREATE TABLE list_a (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE list_b (tenant INTEGER, code TEXT, title TEXT, PRIMARY KEY (tenant, code));
        CREATE TABLE claim (n INTEGER PRIMARY KEY, in_a INTEGER, in_b INTEGER, code TEXT,
                            FOREIGN KEY (in_a, code) REFERENCES list_a(tenant, code),
                            FOREIGN KEY (in_b, code) REFERENCES list_b(tenant, code));
        INSERT INTO list_a VALUES (1, 'x', 'Ex');
        INSERT INTO list_b VALUES (1, 'y', NULL);
        INSERT INTO claim VALUES (1, 1, NULL, 'x'), (2, NULL, 1, 'y');
    """)

    class Unanswering(SQLiteAdapter):
        def execute(self, sql, timeout_s=None):
            if 'JOIN "list_a" u' in sql:
                raise RuntimeError("no answer")
            return super().execute(sql, timeout_s)

    first = _one_run(adapter, _profiled(adapter))
    assert _names(first, "claim.code") == {"x": "Ex"}, "the control"
    after = _added(Unanswering(str(tmp_path / "acme.sqlite")), first, _dictionary(code={"y": "Why"}))
    assert _names(after, "claim.code") == {"x": "Ex", "y": "Why"}


def test_asking_for_two_labels_costs_what_the_tables_hold_not_their_product(tmp_path):
    # No index on the claim's side, and most desks are no claim's. Counted in SQLite's own steps, not in time.
    def steps(rows: int) -> int:
        folder = tmp_path / str(rows)
        folder.mkdir()
        adapter = _source(folder, DESK)
        con = sqlite3.connect(folder / "acme.sqlite")
        con.executemany("INSERT INTO desk VALUES (1, ?, 'North')", [(n,) for n in range(rows)])
        con.executemany("INSERT INTO claim VALUES (?, 1, 1)", [(n,) for n in range(rows)])
        con.commit()
        sent = []

        class Recording(SQLiteAdapter):
            def execute(self, sql, timeout_s=None):
                sent.append(sql)
                return super().execute(sql, timeout_s)

        assert _names(_one_run(Recording(str(folder / "acme.sqlite")), _profiled(adapter)), "claim.owner") == {"1": "North"}
        asked = [sql for sql in sent if "HAVING" in sql]
        assert asked, "the control"
        taken = [0]
        con.set_progress_handler(lambda: taken.__setitem__(0, taken[0] + 1), 100)
        for sql in asked:
            con.execute(sql).fetchall()
        con.close()
        return taken[0]

    assert steps(1_600) < 3 * steps(800)

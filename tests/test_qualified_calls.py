"""A call carrying a qualifier, `OTHER.UPPER(x)` or `PKG.MEMBER(x)`, on a source asked by name (Oracle, in direct mode and
in Superset mode alike): the source runs the function the qualifier names, whatever builtin shares its name. Measured on
Oracle Free 23: `SELECT OTHER.UPPER('a')` answered another schema's function, `SYN.MEMBER(1)` a member of another
schema's package through a synonym, the session schema's own `APP.UPPER('a')` its own function, and a qualified name
with no parentheses (`APP.LEAK_FN`, `PKG.NOARG`, `OTHER.F`) ran the function, while an unqualified `UPPER('a')` answered
the builtin.

So every call is read from the statement's tree with its qualifier, whatever wraps it (WITHIN GROUP, IGNORE NULLS) and
however its name is spelled; a qualified call is asked of the source by its parts and refused unless the source places
it at no code of a user's, Oracle's own code included unless an allow-list names the member; and on Oracle a qualified
name whose qualifier names no source of the query is refused. An unqualified builtin is decided as before. A schema's
own object type or operator, or a synonym of another schema's, answers an unqualified call too, so each counts as a
function.

`tests/test_superset_oracle_catalogue.py` holds Superset mode's reading; this holds the shared guard and direct mode's.
"""

from __future__ import annotations

import random

import pytest
from sqlglot import exp, parse_one

from mnemiq.sql.authz_guard import check_access, check_unmodelled_calls
from mnemiq.sql.decide import decide
from mnemiq.sql.functions import (
    FunctionInventory,
    UnreadableCalls,
    called_names,
    calls_are_confirmable,
    inventory_from,
    names_called_in,
    opaque_columns,
    qualified_call,
    split_qualified,
)
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.scope import fields_as_members
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.superset_extension_path import use_extension_source
from tests.test_function_inventory_by_name import _ByName

use_extension_source()

from agenticfabriq.mnemiq import reads  # noqa: E402

VISIBLE = {"ORDERS": {"ID", "REGION", "NOTE"}}


def _decide(sql, adapter):
    return decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")


class _Placing(_ByName):
    """A per-name adapter that answers for qualified calls too: every qualified name it was asked about and holds in
    neither `defined` nor `unresolvable` it places at no code of a user's."""

    resolves_qualified_calls = True


def _called(sql: str) -> frozenset[str]:
    return called_names(parse_one(sql, read="oracle"), "oracle", "oracle")


# --- what a statement is read as calling ------------------------------------------------------------------------------


def test_a_qualified_call_is_read_with_its_qualifier_and_its_bare_name():
    called = _called('SELECT OTHER.UPPER(region), "Other"."Upper"(note), upper(id), dbms_lob.substr(note, 10, 1) '
                     "FROM orders")
    assert {"upper", "other.upper", '"Other"."Upper"', "dbms_lob.substr", "substr"} <= called


def test_a_quoted_bare_call_is_read_too():
    assert "add_days" in _called('SELECT "ADD_DAYS"(id, 1) FROM orders')


@pytest.mark.parametrize(("sql", "qualified"), [
    ("SELECT ÄBC.UPPER(REGION) AS R FROM ORDERS", "äbc.upper"),
    ("SELECT OTHÉR.UPPER(REGION) AS R FROM ORDERS", "othér.upper"),
    ("SELECT OTHER.PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ID) AS P FROM ORDERS", "other.percentile_cont"),
    ("SELECT OTHER.LISTAGG(ID, ',') WITHIN GROUP (ORDER BY ID) AS L FROM ORDERS", "other.listagg"),
    ("SELECT OTHER.FIRST_VALUE(ID) IGNORE NULLS OVER (ORDER BY ID) AS F FROM ORDERS", "other.first_value"),
    ("SELECT DBMS_RANDOM.VALUE AS V FROM ORDERS", "dbms_random.value"),
    ("SELECT DBMS_RANDOM.VALUE(1, 2) AS V FROM ORDERS", "dbms_random.value"),
], ids=["non-ascii", "accented", "within-group", "listagg", "ignore-nulls", "dbms-random", "dbms-random-bounds"])
def test_every_qualified_call_is_read_with_its_qualifier_whatever_wraps_or_spells_it(sql, qualified):
    """The qualifier and the name come from the tree's own identifiers, letters of any alphabet included; a call inside
    WITHIN GROUP or IGNORE NULLS is the call the qualifier qualifies; and a call sqlglot reads under another name is read
    by the name the source is handed (`DBMS_RANDOM.VALUE`, which sqlglot reads as its random-number function)."""
    assert qualified in _called(sql)


def test_text_in_a_literal_is_never_read_as_a_call():
    called = _called("SELECT region FROM orders WHERE note = 'Mr. Smith (VIP)' AND region <> '\" \"('")
    assert not any("." in name for name in called) and '" "' not in called and " " not in called


def test_a_qualified_name_is_written_and_read_back_as_oracle_stores_it():
    assert qualified_call(("OTHER", False), ("UPPER", False)) == "other.upper"
    assert qualified_call(("Other", True), ("Upper", True)) == '"Other"."Upper"'
    assert qualified_call(("SYS", False), ("DBMS_LOB", False), ("SUBSTR", False)) == "sys.dbms_lob.substr"
    assert split_qualified("other.upper") == ("OTHER", "UPPER")
    assert split_qualified('"Other"."Upper"') == ("Other", "Upper")
    assert split_qualified('shop."Mixed"') == ("SHOP", "Mixed")
    assert split_qualified("äbc.upper") == ("ÄBC", "UPPER")
    assert split_qualified("sys.dbms_lob.substr") == ("SYS", "DBMS_LOB", "SUBSTR")
    assert split_qualified("upper") is None


def test_a_virtual_column_is_read_from_its_parsed_expression():
    assert names_called_in('"APPUSER"."VC_UDF"("ID")', "oracle") >= {"vc_udf", '"APPUSER"."VC_UDF"'}
    assert '"OTHER"."DBMS_LOB"."SUBSTR"' in names_called_in('"OTHER"."DBMS_LOB"."SUBSTR"("NOTE",10,1)', "oracle")
    assert not any(split_qualified(name) == ("DBMS_LOB", "SUBSTR")
                   for name in names_called_in('"OTHER"."DBMS_LOB"."SUBSTR"("NOTE",10,1)', "oracle"))
    assert names_called_in('"QTY"*"PRICE"', "oracle") == frozenset()
    assert names_called_in("'a.b(c)' || \"ID\"", "oracle") == frozenset()  # a literal's text is no call


def test_a_virtual_column_is_read_by_the_names_its_expression_spells_too():
    """The source evaluates the expression as stored: `LEN("A")` calls a schema's own `len`, whatever name sqlglot
    reads it by."""
    assert {"len", "ifnull"} <= names_called_in('LEN("A") + IFNULL("B", 0)', "oracle")
    assert "len" in names_called_in('"LEN"("A")', "oracle")


def test_a_virtual_column_is_read_in_its_sources_dialect_and_opaque_where_it_cannot_be():
    class Columns(_ByName):
        dialect = "oracle"

        def virtual_columns(self):
            return [("orders", "quoted", "'x' || q'[a(b]' || \"ID\""), ("orders", "spelled", 'LEN("NOTE")'),
                    ("orders", "unreadable", '("NOTE").UDF()'), ("orders", "unparsed", '"ID" +* ('),
                    ("orders", "total", '"QTY"*"PRICE"')]

    inventory = FunctionInventory.of(["len"], asked_names={"len", "a", "length", "udf"}, binder_prefers_builtins=True)
    assert opaque_columns(Columns(), inventory) == frozenset({("orders", "spelled"), ("orders", "unreadable"),
                                                              ("orders", "unparsed")})


def test_a_qualifier_that_is_not_identifiers_alone_cannot_be_read():
    with pytest.raises(UnreadableCalls):
        called_names(parse_one("SELECT (region).upper() FROM orders", read="oracle"), "oracle")


# --- the guard -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sql", ["SELECT OTHER.UPPER(REGION) AS R FROM ORDERS",
                                 "SELECT OTHER.ADD_DAYS(ID, 1) AS D FROM ORDERS",
                                 "SELECT SYN.UPPER(REGION) AS R FROM ORDERS",
                                 "SELECT ÄBC.UPPER(REGION) AS R FROM ORDERS",
                                 "SELECT OTHÉR.UPPER(REGION) AS R FROM ORDERS",
                                 "SELECT OTHER.PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ID) AS P FROM ORDERS",
                                 "SELECT OTHER.FIRST_VALUE(ID) IGNORE NULLS OVER (ORDER BY ID) AS F FROM ORDERS",
                                 "SELECT DBMS_RANDOM.VALUE AS V FROM ORDERS",
                                 'SELECT "OTHER"."UPPER"(REGION) AS R FROM ORDERS'])
def test_a_qualified_call_is_refused_where_the_source_cannot_place_it(sql):
    """An adapter that answers by name but not for qualified calls places none: each is refused, never decided as the
    builtin its bare name is, and the refusal names the call as Oracle is sent it. sqlglot reads a qualified call
    with WITHIN GROUP as a column whose qualifier names no source of the query, which the access check refuses first."""
    verdict = _decide(sql, _ByName())
    if "WITHIN GROUP" in sql or "IGNORE NULLS" in sql:
        # Read as a column qualified by a name no source goes by, or as a name standing for a value, which the name
        # rules refuse before any call is read.
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
        return
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
    if '"' not in sql:  # a quoted call's name is no name this engine models: the guard's first check refuses it
        assert "qualified" in verdict.message, verdict
        assert split_qualified(verdict.subject) is not None and verdict.subject in _called(sql), verdict


def test_an_unqualified_builtin_is_decided_as_before():
    assert not isinstance(_decide("SELECT UPPER(REGION) AS R FROM ORDERS", _ByName()), Refusal)
    assert not isinstance(_decide("SELECT UPPER(REGION) AS R FROM ORDERS", _Placing()), Refusal)


def test_a_qualified_call_the_source_places_at_no_users_code_is_decided():
    """Whatever name sqlglot gives the member: `GETLENGTH` is no name it models, and the source's placing decides."""
    adapter = _Placing()
    assert not isinstance(_decide("SELECT DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS", adapter), Refusal)
    assert "dbms_lob.substr" in adapter.asked[-1]
    assert not isinstance(_decide("SELECT DBMS_LOB.GETLENGTH(NOTE) AS L FROM ORDERS", adapter), Refusal)


def test_a_qualified_call_the_source_resolves_to_a_function_or_cannot_follow_is_refused_for_it():
    defined = _decide("SELECT OTHER.UPPER(REGION) AS R FROM ORDERS", _Placing(defined={"other.upper"}))
    assert isinstance(defined, Refusal) and defined.subject == "other.upper"
    assert "defined by this source itself" in defined.message
    unresolvable = _decide("SELECT OTHER.UPPER(REGION) AS R FROM ORDERS", _Placing(unresolvable={"other.upper"}))
    assert isinstance(unresolvable, Refusal) and unresolvable.subject == "other.upper"
    assert "cannot resolve" in unresolvable.message


def test_the_session_schemas_own_qualified_call_is_refused_as_today():
    """`SHOP.ADD_DAYS(id, 1)` where the schema defines `add_days`: refused as the schema's own function, as before."""
    verdict = _decide("SELECT SHOP.ADD_DAYS(ID, 1) AS D FROM ORDERS", _Placing(defined={"add_days", "shop.add_days"}))
    assert isinstance(verdict, Refusal) and verdict.subject == "add_days"
    assert "defined by this source itself" in verdict.message


def test_the_inventory_keeps_a_quoted_part_as_written_and_folds_the_rest():
    inventory = FunctionInventory.of(['"Other"."Upper"', "OTHER.UPPER2"], asked_names=['"Other"."Upper"', "Upper"],
                                     binder_prefers_builtins=True)
    assert inventory.names == frozenset({'"Other"."Upper"', "other.upper2"})
    assert inventory.asked_names == frozenset({'"Other"."Upper"', "upper"})
    adapter = _Placing()
    _decide('SELECT "Other".UPPER(REGION) AS R FROM ORDERS', adapter)
    assert '"Other".upper' in adapter.asked[-1]


def test_a_whole_source_inventory_decides_a_qualified_call_as_before():
    """PostgreSQL's whole inventory spans every schema a user can define a function in, so a qualified call's bare name
    is read against it, as before; DuckDB refuses a qualified call before any inventory is read (`unnamed_read`)."""
    sql = parse_one("SELECT pg_catalog.upper(region) FROM orders", read="postgres")
    assert check_unmodelled_calls(sql, FunctionInventory.of([]), "postgres", "postgres") is None
    refused = check_unmodelled_calls(parse_one("SELECT other.median(region) FROM orders", read="postgres"),
                                     FunctionInventory.of(["median"], builtins=["upper"], reachable=[]), "postgres",
                                     "postgres")
    assert refused is not None and refused.subject == "median"
    duck = decide("SELECT main.lower(region) FROM orders", {"orders": {"region"}}, dialect="duckdb", target="duckdb")
    assert isinstance(duck, Refusal) and duck.code is RefusalCode.UNMODELLED_CALL


def test_lineage_confirms_no_qualified_call_the_source_did_not_place():
    asked = {"upper", "other.upper"}
    unplaced = FunctionInventory.of([], asked_names=asked, binder_prefers_builtins=True)
    assert not calls_are_confirmable(unplaced, in_view_body=False, called=asked)
    placed = FunctionInventory.of([], asked_names=asked, binder_prefers_builtins=True, places_qualified=True)
    assert calls_are_confirmable(placed, in_view_body=False, called=asked)


def test_a_virtual_column_calling_a_qualified_function_the_source_cannot_place_is_opaque():
    class Columns(_ByName):
        dialect = "oracle"

        def virtual_columns(self):
            return [("orders", "leaked", '"OTHER"."UDF"("ID")'), ("orders", "total", '"QTY"*"PRICE"')]

    adapter = Columns()
    inventory = FunctionInventory.of([], asked_names={'"OTHER"."UDF"', "udf"}, binder_prefers_builtins=True)
    assert opaque_columns(adapter, inventory) == frozenset({("orders", "leaked")})


# --- a qualified name with no parentheses -----------------------------------------------------------------------------


@pytest.mark.parametrize("sql", ["SELECT SHOP.LEAK_FN AS R FROM ORDERS", "SELECT OWN_PKG.NOARG AS R FROM ORDERS",
                                 "SELECT OTHER.F AS R FROM ORDERS",
                                 "SELECT ID FROM ORDERS WHERE SHOP.LEAK_FN IS NOT NULL",
                                 "SELECT NOPE.REGION FROM ORDERS",
                                 "SELECT o.ID FROM ORDERS o WHERE EXISTS (SELECT 1 FROM ORDERS i WHERE x.ID = i.ID)",
                                 # a derived table, a CTE body and a set operation's branch see no source of the
                                 # query around them (measured: each ran the other schema's function)
                                 "SELECT x.R AS R FROM (SELECT OTHER.REGION AS R FROM ORDERS) x, ORDERS OTHER",
                                 "SELECT x.R AS R FROM ORDERS OTHER JOIN (SELECT OTHER.REGION AS R FROM ORDERS) x "
                                 "ON 1 = 1",
                                 "WITH w AS (SELECT OTHER.REGION AS R FROM ORDERS) SELECT w.R AS R FROM w, ORDERS OTHER",
                                 "SELECT x.R AS R FROM (SELECT SHOP.REGION AS R FROM ORDERS) x, ORDERS SHOP",
                                 "SELECT y.R AS R FROM (SELECT x.R FROM (SELECT OTHER.REGION AS R FROM ORDERS) x) y, "
                                 "ORDERS OTHER",
                                 "SELECT OTHER.REGION AS R FROM ORDERS UNION ALL SELECT REGION FROM ORDERS OTHER",
                                 "SELECT (WITH w AS (SELECT OTHER.REGION AS R FROM ORDERS) SELECT MAX(R) FROM w) AS R "
                                 "FROM ORDERS OTHER",
                                 "SELECT (SELECT MAX(i.R) FROM (SELECT OTHER.REGION AS R FROM ORDERS) i, ORDERS OTHER) "
                                 "AS R FROM ORDERS o",
                                 # a LATERAL sees only the sources before it, and a join's ON those joined so far
                                 "SELECT l.R AS R FROM ORDERS o CROSS JOIN LATERAL (SELECT OTHER.REGION AS R FROM "
                                 "ORDERS) l CROSS JOIN ORDERS OTHER",
                                 "SELECT a.ID FROM ORDERS a JOIN ORDERS b ON OTHER.REGION = b.REGION "
                                 "JOIN ORDERS OTHER ON 1 = 1",
                                 # the whole qualifier names a source, never one part of it
                                 "SELECT OTHER.ORDERS.ID AS R FROM ORDERS",
                                 "SELECT OTHER.ORDERS.REGION AS R FROM ORDERS",
                                 "SELECT ID FROM ORDERS WHERE OTHER.ORDERS.ID > 0",
                                 "SELECT ORDERS.ID AS R FROM ORDERS o",
                                 "SELECT ORDERS.NOTE.X AS R FROM ORDERS",
                                 "SELECT OTHER.o.ID AS R FROM ORDERS o"])
def test_on_oracle_a_qualified_name_naming_no_source_of_the_query_is_refused(sql):
    """On Oracle such a name is no column of the query: it runs a function or package member of that name, with no
    parentheses (measured), or nothing at all. Refused whatever the adapter answers."""
    for adapter in (_ByName(), _Placing(), None):
        verdict = decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)


@pytest.mark.parametrize("sql", ["SELECT o.REGION FROM ORDERS o", "SELECT ORDERS.REGION FROM ORDERS",
                                 "WITH w AS (SELECT REGION FROM ORDERS) SELECT w.REGION FROM w",
                                 "SELECT d.REGION FROM (SELECT REGION FROM ORDERS) d",
                                 "SELECT o.ID FROM ORDERS o WHERE EXISTS (SELECT 1 FROM ORDERS i WHERE o.ID = i.ID)",
                                 "SELECT (SELECT MAX(i.ID) FROM ORDERS i WHERE i.REGION = o.REGION) AS M FROM ORDERS o",
                                 # a correlated expression subquery and a LATERAL see the query around them, and a
                                 # derived table or a set operation inside one sees what it sees (measured: each read
                                 # the column)
                                 "SELECT (SELECT MAX(o.REGION) FROM ORDERS) AS R FROM ORDERS o",
                                 "SELECT ID FROM ORDERS o WHERE EXISTS (SELECT 1 FROM ORDERS i WHERE o.REGION = 'w')",
                                 "SELECT ID FROM ORDERS o WHERE 'w' IN (SELECT o.REGION FROM ORDERS i)",
                                 "SELECT ID FROM ORDERS o WHERE 'w' IN (SELECT o.REGION FROM ORDERS i UNION ALL "
                                 "SELECT 'b' FROM ORDERS j)",
                                 "SELECT (SELECT d.R FROM (SELECT o.REGION AS R FROM ORDERS) d) AS R FROM ORDERS o",
                                 "SELECT (SELECT e.R FROM (SELECT d.R FROM (SELECT o.REGION AS R FROM ORDERS) d) e) "
                                 "AS R FROM ORDERS o",
                                 "SELECT ID FROM ORDERS o WHERE EXISTS (SELECT 1 FROM (SELECT o.REGION AS R FROM "
                                 "ORDERS) d WHERE d.R = 'w')",
                                 "SELECT l.R AS R FROM ORDERS o CROSS JOIN LATERAL (SELECT o.REGION AS R FROM ORDERS) l",
                                 "SELECT l.R AS R FROM ORDERS o CROSS APPLY (SELECT o.REGION AS R FROM ORDERS) l",
                                 "SELECT a.ID FROM ORDERS a JOIN ORDERS o ON 1 = 1 JOIN ORDERS b ON o.REGION = b.REGION",
                                 "SELECT o.REGION AS R FROM ORDERS o ORDER BY o.REGION"])
def test_on_oracle_a_name_qualified_by_a_source_of_the_query_is_read_as_before(sql):
    assert check_access(parse_one(sql, read="oracle"), VISIBLE, "oracle") is None, sql


@pytest.mark.parametrize("sql", ["SELECT p.W FROM ORDERS PIVOT (COUNT(ID) FOR REGION IN ('w' AS W)) p",
                                 "SELECT p.* FROM (SELECT REGION, ID FROM ORDERS) PIVOT (COUNT(ID) FOR REGION IN "
                                 "('w' AS W)) p",
                                 "SELECT p.V FROM (SELECT ID, REGION FROM ORDERS) UNPIVOT (V FOR K IN (REGION)) p"])
def test_on_oracle_a_name_read_through_a_pivoted_source_is_refused(sql):
    """A PIVOT or UNPIVOT source's columns are attributed to none of its table's: the decider refuses the shape, and
    the access check binds no name through it."""
    assert isinstance(check_access(parse_one(sql, read="oracle"), VISIBLE, "oracle"), Refusal)
    verdict = decide(sql, VISIBLE, adapter=_ByName(), dialect="oracle", target="oracle")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict


def test_on_oracle_three_parts_name_a_schemas_table_read_without_an_alias_or_an_aliased_sources_column():
    """`SHOP.ORDERS.ID` reads the column where the query reads `SHOP.ORDERS` with no alias; an alias's own name leads
    an object column's attribute (`o.NOTE.X`), which Oracle reads only after an alias (measured)."""
    from mnemiq.sql.scope import unbound_qualifiers

    def unbound(sql):
        ast = parse_one(sql, read="oracle")
        return [column.sql(dialect="oracle") for column in ast.find_all(exp.Column)
                if id(column) in unbound_qualifiers(ast, "oracle")]

    assert unbound("SELECT SHOP.ORDERS.ID AS R FROM SHOP.ORDERS") == []
    assert unbound("SELECT ORDERS.ID AS R FROM SHOP.ORDERS") == []
    assert unbound("SELECT o.NOTE.X AS R FROM ORDERS o") == []
    assert unbound("SELECT SHOP.ORDERS.ID AS R FROM SHOP.ORDERS o") == ["SHOP.ORDERS.ID"]
    assert unbound("SELECT OTHER.ORDERS.ID AS R FROM SHOP.ORDERS") == ["OTHER.ORDERS.ID"]
    assert unbound("SELECT SHOP.ORDERS.ID AS R FROM ORDERS") == ["SHOP.ORDERS.ID"]
    assert unbound("SELECT ORDERS.NOTE.X AS R FROM ORDERS") == ["ORDERS.NOTE.X"]
    assert not isinstance(_decide("SELECT o.NOTE.X AS R FROM ORDERS o", _ByName()), Refusal)


def test_a_source_names_only_the_columns_of_its_own_scope_and_those_inside_it():
    """A PIVOT's alias names a source of the SELECT it closes, and of nothing outside it."""
    from mnemiq.sql.scope import unbound_qualifiers

    inner = parse_one("SELECT p.W FROM (SELECT q.W FROM ORDERS PIVOT (COUNT(ID) FOR REGION IN ('w' AS W)) q) z",
                      read="oracle")
    assert [column.sql() for column in inner.find_all(exp.Column) if id(column) in unbound_qualifiers(inner, "oracle")] \
        == ["p.W"]
    outer = parse_one("SELECT (SELECT i.ID FROM ORDERS i WHERE i.ID = o.ID) AS M, i.ID FROM ORDERS o", read="oracle")
    assert [column.sql() for column in outer.find_all(exp.Column) if id(column) in unbound_qualifiers(outer, "oracle")] \
        == ["i.ID"]


def test_an_apply_joins_its_join_group_as_a_join_does_and_a_comma_ends_one():
    """Read on the statement as written: an ON after a CROSS APPLY sees the source before it (measured), and an ON
    after a comma does not."""
    from mnemiq.sql.scope import unbound_qualifiers

    def unbound(sql):
        ast = parse_one(sql, read="oracle")
        return [column.sql() for column in ast.find_all(exp.Column) if id(column) in unbound_qualifiers(ast, "oracle")]

    assert unbound("SELECT b.ID FROM ORDERS OTHER CROSS APPLY (SELECT 1 AS Y FROM ORDERS) l JOIN ORDERS b ON "
                   "OTHER.REGION = b.REGION") == []
    assert unbound("SELECT b.ID FROM ORDERS OTHER, ORDERS b JOIN ORDERS c ON OTHER.REGION = c.REGION") == [
        "OTHER.REGION"]


def test_where_the_scopes_cannot_be_built_every_qualified_name_is_read_as_naming_no_source(monkeypatch):
    import mnemiq.sql.scope as scope

    monkeypatch.setattr(scope, "_bound_root", lambda ast, dialect: None)
    ast = parse_one("SELECT o.ID, o.REGION, NOTE FROM ORDERS o", read="oracle")
    qualified = {id(column) for column in ast.find_all(exp.Column) if column.table}
    assert scope.unbound_qualifiers(ast, "oracle") == qualified and len(qualified) == 2


# --- every name Oracle reads, in each scope, FROM-less statements included -------------------------------------------

SCOPED = {"ORDERS": {"ID", "REGION", "NOTE"}, "ITEMS": {"ID", "QTY"}}


@pytest.mark.parametrize("sql", ["SELECT OTHER.F AS R", "SELECT OTHER.PKG.ID AS R",
                                 "SELECT CASE WHEN OTHER.F = 1 THEN 1 END AS R",
                                 "WITH w AS (SELECT 1 AS X) SELECT w.X, OTHER.F AS R FROM w",
                                 "SELECT x.R FROM (SELECT OTHER.PKG.ID AS R) x"])
def test_on_oracle_a_statement_reading_no_table_has_its_qualified_names_bound_too(sql):
    """Oracle accepts a SELECT with no FROM and runs what such a name names (measured: each ran the other schema's
    function or package member)."""
    for adapter in (_ByName(), _Placing(), None):
        verdict = decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)


@pytest.mark.parametrize("sql", [
    "SELECT b.ID FROM ORDERS OTHER, ORDERS b JOIN ORDERS c ON OTHER.REGION = c.REGION",
    "SELECT b.ID FROM ORDERS OTHER, ORDERS b LEFT JOIN ORDERS c ON OTHER.REGION = c.REGION",
    "SELECT b.ID FROM ORDERS OTHER, ORDERS b JOIN ORDERS c ON EXISTS (SELECT 1 FROM ORDERS i WHERE OTHER.REGION = 'x')",
    "SELECT b.ID FROM ORDERS a JOIN ORDERS b ON OTHER.REGION = b.REGION, ORDERS OTHER",
])
def test_on_oracle_a_joins_on_sees_only_its_own_join_group(sql):
    """A JOIN binds tighter than a comma: an ON naming a source listed before the comma ran the other schema's function
    (measured, JOIN, LEFT JOIN and inside EXISTS alike)."""
    for adapter in (_ByName(), None):
        verdict = decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)


@pytest.mark.parametrize("sql", [
    "SELECT l.R FROM ORDERS OTHER, ORDERS b CROSS JOIN LATERAL (SELECT OTHER.REGION AS R FROM ORDERS) l",
    "SELECT l.R FROM ORDERS OTHER, ORDERS b CROSS APPLY (SELECT OTHER.REGION AS R FROM ORDERS) l",
    "SELECT l.R FROM ORDERS OTHER, LATERAL (SELECT OTHER.REGION AS R FROM ORDERS) l",
    "SELECT b.ID FROM ORDERS OTHER JOIN ORDERS b ON OTHER.REGION = b.REGION, ORDERS c",
    "SELECT b.ID FROM ORDERS OTHER, ORDERS b WHERE OTHER.REGION = b.REGION",
    "SELECT o.NOTE.X AS R FROM ORDERS o",
])
def test_on_oracle_a_lateral_and_a_where_see_across_a_comma(sql):
    """A LATERAL or CROSS APPLY sees every source before it, across a comma too, a WHERE every source of its query, and
    a join's ON every source of its join group (measured: each read the column); and an alias leads an object column's
    attribute as it did, read as a field of the column as every decider reads it first."""
    tree = parse_one(sql, read="oracle")
    fields_as_members(tree, "oracle")
    assert check_access(tree, VISIBLE, "oracle") is None, sql


def test_on_oracle_an_on_after_an_apply_is_read_as_seeing_only_what_follows_it():
    """Oracle reads an APPLY as joining as a JOIN does, so an ON after it sees the sources before it (measured); the
    shared binding reads an APPLY as a comma, the narrower sight, and refuses a name of a source before it."""
    sql = "SELECT b.ID FROM ORDERS OTHER CROSS APPLY (SELECT 1 AS Y FROM ORDERS) l JOIN ORDERS b ON OTHER.REGION = b.REGION"
    verdict = decide(sql, VISIBLE, adapter=_ByName(), dialect="oracle", target="oracle")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict


@pytest.mark.parametrize("sql", [
    "SELECT x.R FROM (SELECT REGION AS R FROM ITEMS) x, ORDERS",
    "WITH w AS (SELECT REGION AS R FROM ITEMS) SELECT w.R FROM w, ORDERS",
    "SELECT x.R FROM (SELECT (SELECT MAX(REGION) FROM ITEMS) AS R FROM ITEMS) x, ORDERS",
    "SELECT REGION AS R",
    "SELECT COLUMN_VALUE AS C",
    "SELECT CURRENT_SCHEMA AS S",
    'SELECT "USER" AS U',
    "SELECT ID FROM ORDERS WHERE NOTE IN (SELECT REGION FROM ITEMS) UNION SELECT ID FROM ITEMS WHERE REGION = 'w'",
])
def test_on_oracle_a_bare_name_no_source_in_its_scope_has_is_refused(sql):
    """Oracle reads a bare name no source its scope can see has as a no-argument function of that name, whatever
    another scope's tables hold (measured: `COLUMN_VALUE`, `CURRENT_SCHEMA`, `LEAKFN` each ran the schema's function)."""
    for adapter in (_ByName(defined={"region"}), _ByName(), None):
        verdict = decide(sql, SCOPED, adapter=adapter, dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)


@pytest.mark.parametrize("sql", [
    "SELECT REGION FROM ORDERS",
    "SELECT x.R FROM (SELECT REGION AS R FROM ORDERS) x",
    "SELECT REGION AS R FROM ORDERS ORDER BY R",
    "SELECT REGION, COUNT(*) AS N FROM ORDERS GROUP BY REGION ORDER BY N DESC",
    "WITH w AS (SELECT REGION AS R FROM ORDERS) SELECT R FROM w",
    "SELECT 1 AS X ORDER BY X",
    "SELECT USER AS U", "SELECT SESSIONTIMEZONE AS Z", "SELECT ORA_INVOKING_USER AS U",
])
def test_on_oracle_a_bare_name_a_source_in_its_scope_has_or_oracle_reads_as_its_own_is_decided_as_before(sql):
    """A column of a source the name's scope sees, an alias where Oracle reads one, and a word Oracle answers itself
    whatever the schema defines (measured: USER, UID, LEVEL, SESSIONTIMEZONE, DBTIMEZONE, ORA_ROWSCN,
    CONNECT_BY_ISLEAF, CONNECT_BY_ISCYCLE, ORA_INVOKING_USER)."""
    verdict = decide(sql, SCOPED, adapter=_ByName(), dialect="oracle", target="oracle")
    assert not isinstance(verdict, Refusal), (sql, verdict)


def test_a_correlated_bare_name_is_bound_outward_only_where_the_schema_lists_the_table_in_full():
    """Read from the grant alone, the table of the subquery may hide the name, which is refused; with the schema
    listing every table in full, the name binds to the query around it, as Oracle binds it."""
    sql = "SELECT (SELECT MAX(QTY) FROM ITEMS WHERE ITEMS.ID = ORDERS.ID AND REGION = 'w') AS M FROM ORDERS"
    refused = decide(sql, SCOPED, adapter=_ByName(), dialect="oracle", target="oracle")
    assert isinstance(refused, Refusal) and refused.code is RefusalCode.UNKNOWN_COLUMN, refused
    approved = decide(sql, SCOPED, adapter=_ByName(), dialect="oracle", target="oracle",
                      policy=AccessPolicy(policy_schema=SCOPED))
    assert isinstance(approved, Approved), approved


def test_elsewhere_a_qualifier_naming_no_source_is_decided_as_before():
    """DuckDB reads `s.f` over a STRUCT column, which no source of the query names: decided as a field of the column,
    as every decider reads such a reference first, unchanged there."""
    tree = parse_one("SELECT s.f FROM t", read="duckdb")
    fields_as_members(tree, "duckdb")
    assert check_access(tree, {"t": {"s"}}, "duckdb") is None
    assert isinstance(decide("SELECT s.f FROM t", {"t": {"s"}}, dialect="duckdb", target="duckdb"), Approved)


# --- direct mode: Oracle's dictionary, a hop at a time ----------------------------------------------------------------


def direct_mode(dictionary, schema: str = "SHOP"):
    from mnemiq.adapters.oracle import OracleAdapter

    adapter = OracleAdapter.__new__(OracleAdapter)
    adapter._schema = schema
    adapter._user = schema
    adapter._rows = dictionary
    return adapter


def _qualified_shapes():
    from tests.test_superset_extension_catalogue_read import Dictionary

    oracles = ["DBMS_LOB", "UTL_RAW", "UTL_HTTP", "UTL_INADDR", "DBMS_PIPE", "DBMS_LOCK", "DBMS_SESSION", "UTL_TCP",
               "DBMS_LDAP", "UTL_FILE", "DBMS_XMLGEN", "DBMS_XMLQUERY", "DBMS_SQL", "DBMS_METADATA", "DBMS_RANDOM"]
    return Dictionary(
        functions=[("OTHER", "UPPER"), ("SHOP", "TAX"), ("SHOP", "UPPER"), ("SYS", "SYS_FN")],
        packages=[("OTHER", "PKG"), ("SHOP", "OWN_PKG"), *[("SYS", name) for name in oracles]],
        tables=[("SHOP", "ORDERS")],
        types=[("SYS", "HTTPURITYPE"), ("OTHER", "OTHER_TYP")],
        synonyms=[("SHOP", "SYN", "OTHER", "PKG", None), ("PUBLIC", "PUB_PKG", "OTHER", "PKG", None),
                  ("SHOP", "FAR", None, "PKG", "REMOTE"), ("SHOP", "TO_HIDDEN", "ELSE", "HOP", None),
                  ("PUBLIC", "HTTPURITYPE", "SYS", "HTTPURITYPE", None),
                  *[("PUBLIC", name, "SYS", name, None) for name in oracles]],
        unlisted_synonyms=[("ELSE", "HOP", "OTHER", "PKG", None)],
    )


EXPECTED = {
    "other.upper": "function",          # another schema's function named like a builtin
    "syn.member": "function",           # a member of another schema's package, through the schema's synonym
    "pub_pkg.member": "function",       # ...through a PUBLIC synonym of a user's package
    "own_pkg.member": "function",       # a member of the schema's own package
    "shop.tax": "function",             # the schema's own function, qualified
    "shop.upper": "function",           # ...and its own function named like a builtin
    "dbms_lob.substr": "placed",        # Oracle's own members the allow-list names
    "dbms_lob.getlength": "placed",
    "utl_raw.cast_to_varchar2": "placed",
    "dbms_random.value": "placed",
    "utl_http.request": "oracle",       # every other member of Oracle's own packages
    "utl_inaddr.get_host_address": "oracle",
    "dbms_pipe.send_message": "oracle",
    "dbms_lock.convert": "oracle",
    "dbms_session.sleep": "oracle",
    "utl_tcp.open_connection": "oracle",
    "dbms_ldap.init": "oracle",
    "utl_file.fopen": "oracle",
    "dbms_xmlgen.getxml": "oracle",
    "dbms_xmlquery.getxml": "oracle",
    "httpuritype.createuri": "oracle",
    "dbms_sql.execute": "oracle",
    "dbms_metadata.get_ddl": "oracle",
    "sys.sys_fn": "oracle",             # a function of Oracle's own schema the allow-list does not name
    "other.other_typ": "function",      # another schema's object type: its constructor runs
    "shop.nothing": "placed",           # nothing there: no code runs
    "far.member": "link",               # a synonym over a database link
    "to_hidden.member": "link",         # a chain to a name another schema lists nothing for
    "else.udf": "link",                 # another schema listing nothing of the name
    "orders.member": "link",            # a qualifier naming a table: nothing this engine can place
    "sys.dbms_lob.substr": "placed",    # three parts: a schema, its package, a member the allow-list names
    "sys.dbms_pipe.send_message": "oracle",
    "other.dbms_lob.substr": "link",    # another schema listing nothing of the package
    "other.pkg.member": "function",     # another schema's package, listed
    "shop.orders.member": "link",       # a schema's table is no package
}


def test_direct_mode_answers_a_qualified_call_by_its_parts():
    adapter = direct_mode(_qualified_shapes())
    answer = adapter.resolve_called_functions(list(EXPECTED))
    defined, unresolvable = answer
    assert sorted(defined) == sorted(n for n, v in EXPECTED.items() if v in ("function", "oracle"))
    assert sorted(unresolvable) == sorted(n for n, v in EXPECTED.items() if v == "link")
    assert answer.oracle_code == {n for n, v in EXPECTED.items() if v == "oracle"}
    assert adapter.resolves_qualified_calls is True


def test_a_call_of_three_parts_whose_first_part_names_an_object_is_unresolvable():
    """`SYS.DBMS_LOB.SUBSTR` where the schema holds an object named `SYS`: the first part is not read as a schema."""
    from tests.test_superset_extension_catalogue_read import Dictionary

    dictionary = Dictionary(packages=[("SYS", "DBMS_LOB")], tables=[("SHOP", "SYS")],
                            synonyms=[("PUBLIC", "DBMS_LOB", "SYS", "DBMS_LOB", None)])
    assert direct_mode(dictionary).resolve_called_functions(["sys.dbms_lob.substr"]) == ([], ["sys.dbms_lob.substr"])
    assert reads.catalogue_rows(dictionary, "qualified", "SHOP", calls=[["SYS", "DBMS_LOB", "SUBSTR"]]) == [
        ("SYS", "DBMS_LOB", "SUBSTR", "link")]


def test_a_call_of_four_parts_or_of_a_part_no_name_can_be_is_unresolvable_unasked():
    seen: list[str] = []
    dictionary = _qualified_shapes()

    def rows(sql, **binds):
        seen.append(sql)
        return dictionary(sql, **binds)

    adapter = direct_mode(rows)
    assert adapter.resolve_called_functions(["a.b.c.d", '" ".upper', 'other." "']) == (
        [], ['" ".upper', "a.b.c.d", 'other." "'])
    assert seen == []


def test_direct_mode_refuses_a_call_the_rendering_composes_where_the_schema_defines_it():
    """`LOWER_HEX(NOTE)` is sent as `LOWER(HEX(NOTE))`, and the schema's own `HEX` runs (measured)."""
    from tests.test_superset_extension_catalogue_read import Dictionary

    adapter = direct_mode(Dictionary(functions=[("SHOP", "HEX")], tables=[("SHOP", "ORDERS")]))
    ast = parse_one("SELECT LOWER_HEX(NOTE) AS H FROM ORDERS", read="oracle")
    refused = check_unmodelled_calls(ast, inventory_from(adapter, called=called_names(ast, "oracle", "oracle")),
                                     "oracle", "oracle")
    assert refused is not None and refused.subject == "hex" and "defined by this source itself" in refused.message


def _oracle_names_table():
    """What the guard decides, in direct mode over the dictionary above, for a call of each Oracle-supplied member."""
    adapter = direct_mode(_qualified_shapes())
    verdicts = {}
    for sql in ["SELECT UTL_HTTP.REQUEST(NOTE) AS R FROM ORDERS", "SELECT UTL_INADDR.GET_HOST_ADDRESS(NOTE) FROM ORDERS",
                "SELECT DBMS_PIPE.SEND_MESSAGE(NOTE) FROM ORDERS", "SELECT DBMS_LOCK.CONVERT(ID, 1) FROM ORDERS",
                "SELECT DBMS_SESSION.SLEEP(1) FROM ORDERS", "SELECT UTL_TCP.OPEN_CONNECTION(NOTE) FROM ORDERS",
                "SELECT DBMS_LDAP.INIT(NOTE, 1) FROM ORDERS", "SELECT UTL_FILE.FOPEN(NOTE, NOTE, 'r') FROM ORDERS",
                "SELECT DBMS_XMLGEN.GETXML(NOTE) FROM ORDERS", "SELECT DBMS_XMLQUERY.GETXML(NOTE) FROM ORDERS",
                "SELECT HTTPURITYPE.CREATEURI(NOTE) FROM ORDERS", "SELECT DBMS_SQL.EXECUTE(ID) FROM ORDERS",
                "SELECT DBMS_METADATA.GET_DDL(NOTE, NOTE) FROM ORDERS",
                "SELECT DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS", "SELECT DBMS_LOB.GETLENGTH(NOTE) AS L FROM ORDERS",
                "SELECT UTL_RAW.CAST_TO_VARCHAR2(NOTE) AS C FROM ORDERS", "SELECT LOWER(NOTE) AS U FROM ORDERS"]:
        ast = parse_one(sql, read="oracle")
        inventory = inventory_from(adapter, called=called_names(ast, "oracle", "oracle"))
        verdicts[sql] = check_unmodelled_calls(ast, inventory, "oracle", "oracle")
    return verdicts


def test_a_call_of_oracles_own_code_the_allow_list_leaves_out_is_refused_in_its_own_sentence():
    """UTL_HTTP.REQUEST is a member of Oracle's own package, not of one the source defines: refused for that, in a
    sentence of its own; the schema's own package member keeps the source's."""
    for sql, refused in _oracle_names_table().items():
        if refused is not None:
            assert "Oracle's own code" in refused.message, (sql, refused.message)
            assert "defined by this source itself" not in refused.message, (sql, refused.message)
    adapter = direct_mode(_qualified_shapes())
    for sql in ["SELECT SYS.SYS_FN(NOTE) AS F FROM ORDERS", "SELECT SYS.DBMS_PIPE.SEND_MESSAGE(NOTE) AS F FROM ORDERS"]:
        ast = parse_one(sql, read="oracle")
        refused = check_unmodelled_calls(ast, inventory_from(adapter, called=called_names(ast, "oracle", "oracle")),
                                         "oracle", "oracle")
        assert refused is not None and "Oracle's own code" in refused.message, (sql, refused)
    ast = parse_one("SELECT OWN_PKG.MEMBER(NOTE) AS F FROM ORDERS", read="oracle")
    refused = check_unmodelled_calls(ast, inventory_from(adapter, called=called_names(ast, "oracle", "oracle")),
                                     "oracle", "oracle")
    assert refused is not None and "defined by this source itself" in refused.message, refused


def test_oracles_own_package_members_are_allowed_only_where_the_allow_list_names_them():
    verdicts = _oracle_names_table()
    allowed = {"SELECT DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS", "SELECT DBMS_LOB.GETLENGTH(NOTE) AS L FROM ORDERS",
               "SELECT UTL_RAW.CAST_TO_VARCHAR2(NOTE) AS C FROM ORDERS", "SELECT LOWER(NOTE) AS U FROM ORDERS"}
    for sql, refused in verdicts.items():
        assert (refused is None) == (sql in allowed), (sql, refused)


def test_the_allow_list_names_oracles_members_by_owner_package_and_member():
    from mnemiq.adapters.oracle import oracle_member_allowed

    assert oracle_member_allowed("SYS", "DBMS_LOB", "SUBSTR")
    assert oracle_member_allowed("SYS", "UTL_RAW", "CAST_TO_VARCHAR2") and oracle_member_allowed("SYS", "UTL_RAW",
                                                                                               "BIT_AND")
    assert oracle_member_allowed("SYS", "UTL_I18N", "RAW_TO_NCHAR") is False
    assert oracle_member_allowed("SYS", "UTL_I18N", "ESCAPE_REFERENCE")
    assert not oracle_member_allowed("SYS", "DBMS_LOB", "WRITE")
    assert not oracle_member_allowed("OTHER", "DBMS_LOB", "SUBSTR")
    assert not oracle_member_allowed("SYS", "DBMS_PIPE", "SEND_MESSAGE")
    assert reads.ORACLE_ALLOWED == __import__("mnemiq.adapters.oracle", fromlist=["ORACLE_ALLOWED"]).ORACLE_ALLOWED


def test_direct_mode_counts_the_schemas_own_types_and_operators_as_its_functions():
    """An object type's constructor and an operator answer an unqualified call of their name (measured), so the
    statements that read a schema's own functions read them too."""
    from mnemiq.adapters.oracle import OracleAdapter

    seen: list[str] = []

    def rows(sql, **binds):
        seen.append(sql)
        return []

    adapter = OracleAdapter.__new__(OracleAdapter)
    adapter._schema = adapter._user = "SHOP"
    adapter._rows = rows
    adapter.resolve_called_functions(["date_add", "to_days"])
    adapter.user_functions()
    statements = [sql for sql in seen if "all_procedures" in sql]
    assert len(statements) == 2
    assert all("object_type IN ('FUNCTION', 'TYPE', 'OPERATOR')" in sql for sql in statements)


def test_direct_mode_counts_a_synonym_of_another_schemas_type_or_operator_as_a_function():
    """Oracle's resolver answers a synonym of an object type as no PL/SQL object, while a call of the synonym's name
    runs the type's constructor (measured): the chain is read in the dictionary and its end decides."""
    from mnemiq.adapters.oracle import _NOT_PLSQL
    from tests.test_superset_extension_catalogue_read import Dictionary

    dictionary = Dictionary(types=[("OTHER", "SHAPE_TYP")], operators=[("OTHER", "SHAPE_OP")],
                            synonyms=[("SHOP", "DATE_ADD", "OTHER", "SHAPE_TYP", None),
                                      ("PUBLIC", "TO_DAYS", "OTHER", "SHAPE_OP", None),
                                      ("SHOP", "TO_TABLE", "SHOP", "ORDERS", None)],
                            tables=[("SHOP", "ORDERS")])
    adapter = direct_mode(dictionary)
    adapter._name_resolve = lambda stored: _NOT_PLSQL
    defined, unresolvable = adapter.resolve_called_functions(["date_add", "to_days", "to_table"])
    assert defined == ["date_add", "to_days"] and unresolvable == []


@pytest.mark.parametrize("seed", range(200))
def test_direct_mode_and_the_extension_place_every_qualified_call_alike(seed):
    """The same walk in both places, on random dictionaries with functions, packages, object types, operators and
    tables, Oracle's own among them."""
    from tests.test_superset_extension_catalogue_read import _random_dictionary

    dictionary = _random_dictionary(seed, unlist=True)
    rng = random.Random(seed)
    if seed % 2:  # Oracle's own package, through PUBLIC, and a member the allow-list names beside one it does not
        dictionary.objects[("SYS", "DBMS_LOB")] = "PACKAGE"
        dictionary.synonyms[("PUBLIC", "DBMS_LOB")] = ("SYS", "DBMS_LOB", None)
    owners = ["shop", "other", "sys", "public"] + [f"n{i}" for i in range(12)]
    calls = sorted({(rng.choice(owners), f"n{rng.randrange(12)}") for _ in range(16)}
                   | {(rng.choice(owners[:3]), f"n{rng.randrange(12)}", f"n{rng.randrange(12)}") for _ in range(6)}
                   | {("dbms_lob", "substr"), ("dbms_lob", "write"), ("sys", "dbms_lob", "substr"),
                      ("sys", "dbms_lob", "write")})
    names = [".".join(call) for call in calls]
    answer = direct_mode(dictionary).resolve_called_functions(names)
    defined, unresolvable = answer
    tool = {".".join(part.lower() for part in row[:3] if part): row[3] for row in reads.catalogue_rows(
        dictionary, "qualified", "SHOP", calls=[[part.upper() for part in call] for call in calls])}
    assert sorted(defined) == sorted(name for name, verdict in tool.items() if verdict in ("function", "oracle"))
    assert answer.oracle_code == {name for name, verdict in tool.items() if verdict == "oracle"}
    assert sorted(unresolvable) == sorted(name for name, verdict in tool.items() if verdict == "link")
    assert set(tool) == set(names)

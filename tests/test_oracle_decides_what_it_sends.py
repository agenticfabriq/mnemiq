"""On an Oracle target, the decider decides the statement Oracle receives and sends only that statement.

The statement is rendered for Oracle and read back by Oracle's own parser, and every check and every rewrite (the row
cap, the masks, the row filters) runs on that tree. What is sent is the rewritten tree's rendering, and only where it
reads back as that tree, node for node; otherwise the statement is refused as one that cannot be sent as decided.

Every name in it is bound as Oracle binds it: an unquoted name folds to upper case and a quoted one is kept as
written; a name is read in the scope Oracle reads it in, over every column of every table in reach, the columns the
grant leaves out included; and the grant, the deny and the mask are checked on the column it binds to. A name that
binds to no column is refused, but for the words Oracle answers itself. Measured on Oracle Free 23 with two accounts:
a correlated name reads the nearest source that has it, the query around included; a quoted alias is read only by the
name it was written with, so `ORDER BY leakfn` beside `AS "leakfn"` ran the schema's function LEAKFN; a bare ORDER BY
item names a select alias before a column of the same name.
"""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp

from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.qualify import object_key
from mnemiq.sql.rls import PIN_NAME
from mnemiq.sql.verdict import Approved, Refusal, RefusalCode
from tests.test_function_inventory_by_name import _ByName

# ORDERS.SECRET is a column the grant leaves out; LEDGER's SECRET is granted.
GRANT = {"ORDERS": {"ID", "REGION", "NOTE"}, "ITEMS": {"ID", "QTY"}, "LEDGER": {"ID", "SECRET"}}
SCHEMA = {"ORDERS": {"ID", "REGION", "NOTE", "SECRET"}, "ITEMS": {"ID", "QTY"}, "LEDGER": {"ID", "SECRET"}}
HIDDEN = AccessPolicy(policy_schema=SCHEMA)


def _decide(sql, visible=GRANT, policy=HIDDEN, adapter=None, dialect="oracle"):
    return decide(sql, visible, adapter=_ByName() if adapter is None else adapter, dialect=dialect,
                  target="oracle", policy=policy)


def _refused(verdict, code, subject=None):
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code is code, verdict
    if subject is not None:
        assert verdict.subject == subject, verdict


def _sent(verdict) -> exp.Expression:
    assert isinstance(verdict, Approved), verdict
    return sqlglot.parse_one(verdict.target_sql, read="oracle")


# --- a mask, on the column Oracle reads ------------------------------------------------------------------------------

WEEKS = {"ORDERS": {"ID", "WEEK"}, "SAFE": {"WEEK"}}
MASKED_WEEK = AccessPolicy(masked={("ORDERS", "WEEK")}, policy_schema=WEEKS)


def test_a_statement_oracles_printer_cannot_write_as_it_reads_is_refused_before_it_is_decided():
    """sqlglot writes `WEEK_START(ID)` for Oracle as `WEEK`, which Oracle reads as ORDERS.WEEK, saying it cannot write
    the call; the statement is refused there, with SAFE.WEEK read in a subquery or not."""
    for sql in ["SELECT WEEK_START(ID) AS X, (SELECT WEEK FROM SAFE) AS Y FROM ORDERS",
                "SELECT WEEK_START(ID) AS X FROM ORDERS"]:
        for policy in (MASKED_WEEK, AccessPolicy(policy_schema=WEEKS)):
            _refused(_decide(sql, WEEKS, policy), RefusalCode.UNPRINTABLE_FOR_TARGET)


def test_a_rendering_that_reads_a_column_the_statement_does_not_is_refused_though_another_scope_reads_its_name():
    """Read by the column Oracle binds each name to: the rendering's outer WEEK is ORDERS.WEEK, which the statement as
    written never reads, though it reads SAFE.WEEK under the same spelling."""
    from mnemiq.sql.authz_guard import reads_only_what_it_names

    def read(sql):
        return sqlglot.parse_one(sql, read="oracle")

    refused = reads_only_what_it_names(read("SELECT WEEK AS X, (SELECT WEEK FROM SAFE) AS Y FROM ORDERS"),
                                       read("SELECT ID AS X, (SELECT WEEK FROM SAFE) AS Y FROM ORDERS"), WEEKS)
    _refused(refused, RefusalCode.UNKNOWN_COLUMN, "WEEK")
    assert reads_only_what_it_names(read("SELECT WEEK AS X FROM ORDERS"), read("SELECT WEEK AS X FROM ORDERS"),
                                    WEEKS) is None
    unread = reads_only_what_it_names(read("SELECT ORDERS.ID FROM ORDERS, SAFE"), read("SELECT ORDERS.ID FROM ORDERS"),
                                      WEEKS)
    _refused(unread, RefusalCode.UNKNOWN_TABLE, "SAFE")


def _wrapped_with_null(sent: exp.Expression, table: str, column: str) -> bool:
    """Whether every read of `table` in the sent statement is the policy's derived table, projecting `column` as
    NULL."""
    reads = [node for node in sent.find_all(exp.Table) if node.name == table]
    for node in reads:
        select = node.find_ancestor(exp.Select)
        projected = {projection.alias_or_name: projection for projection in select.expressions}
        if not isinstance(select.parent, exp.Subquery) or not isinstance(projected.get(column), exp.Alias) \
                or not isinstance(projected[column].this, exp.Null):
            return False
    return bool(reads)


def test_a_masked_column_is_masked_where_oracle_reads_it_and_a_column_of_its_name_elsewhere_is_not():
    sent = _sent(_decide("SELECT WEEK AS X, (SELECT WEEK FROM SAFE) AS Y FROM ORDERS", WEEKS, MASKED_WEEK))
    assert _wrapped_with_null(sent, "ORDERS", "WEEK"), sent.sql("oracle")
    assert all(not isinstance(node.find_ancestor(exp.Select).parent, exp.Subquery) or node.find_ancestor(
        exp.Select).find(exp.Null) is None for node in sent.find_all(exp.Table) if node.name == "SAFE")


@pytest.mark.parametrize("sql", ["SELECT l.W FROM ORDERS o CROSS APPLY (SELECT o.WEEK AS W FROM ITEMS) l",
                                 "SELECT o.WEEK AS W FROM ORDERS o CROSS APPLY (SELECT ITEMS.ID AS I FROM ITEMS) l"])
def test_a_masked_column_is_masked_in_the_statement_as_oracle_receives_it(sql):
    """sqlglot writes CROSS APPLY for Oracle as INNER JOIN LATERAL: the mask is applied to that statement, the one
    sent, and the statement sent reads back as it."""
    visible = {"ORDERS": {"ID", "WEEK"}, "ITEMS": {"ID"}}
    sent = _sent(_decide(sql, visible, AccessPolicy(masked={("ORDERS", "WEEK")}, policy_schema=visible)))
    assert _wrapped_with_null(sent, "ORDERS", "WEEK"), sent.sql("oracle")
    assert sent.find(exp.Lateral) is not None and "CROSS APPLY" not in sent.sql(dialect="oracle")


@pytest.mark.parametrize("call", ["SESSION_USER()", "LOCALTIME()", "CURRENT_CATALOG()"])
def test_a_call_the_rendering_writes_as_a_column_the_statement_never_reads_is_refused(call):
    """sqlglot writes each for Oracle as a bare word, which Oracle reads as the column of that name where the table
    has one."""
    word = call[:-2]
    visible = {"ORDERS": {"ID", word}}
    _refused(_decide(f"SELECT {call} AS U FROM ORDERS", visible, AccessPolicy(policy_schema=visible)),
             RefusalCode.UNKNOWN_COLUMN, word)


def test_a_masked_column_a_correlated_subquery_projects_is_masked_in_what_is_sent():
    """`(SELECT WEEK FROM ITEMS)` reads ORDERS.WEEK, the query around it, as Oracle binds it."""
    visible = {"ORDERS": {"ID", "WEEK"}, "ITEMS": {"ID"}}
    policy = AccessPolicy(masked={("ORDERS", "WEEK")}, policy_schema=visible)
    sent = _sent(_decide("SELECT ID, (SELECT MAX(ID) FROM ITEMS WHERE ITEMS.ID = ORDERS.ID) AS M, "
                         "(SELECT WEEK FROM ITEMS WHERE ITEMS.ID = ORDERS.ID) AS W FROM ORDERS", visible, policy))
    assert _wrapped_with_null(sent, "ORDERS", "WEEK"), sent.sql("oracle")


@pytest.mark.parametrize(("policy", "code"), [
    (AccessPolicy(masked={("ORDERS", "WEEK")}, policy_schema={"ORDERS": {"ID", "WEEK"}, "ITEMS": {"ID"}}),
     RefusalCode.MASKED_COLUMN_IN_PREDICATE),
    (AccessPolicy(denied={("ORDERS", "WEEK")}, policy_schema={"ORDERS": {"ID", "WEEK"}, "ITEMS": {"ID"}}),
     RefusalCode.UNAUTHORIZED_COLUMN),
], ids=["masked", "denied"])
def test_a_correlated_name_is_checked_against_the_deny_and_the_mask_of_the_column_it_binds_to(policy, code):
    visible = {"ORDERS": {"ID", "WEEK"}, "ITEMS": {"ID"}}
    for sql in ["SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM ITEMS WHERE WEEK = 7)",
                "SELECT (SELECT MAX(WEEK) FROM ITEMS) AS M FROM ORDERS"]:
        _refused(_decide(sql, visible, policy), code, "WEEK")


def test_a_rewrite_that_leaves_a_masked_column_readable_is_refused(monkeypatch):
    """The rewritten statement is bound again before it is sent: one that would read a masked column as stored is
    refused as the policy's, whatever the rewrite did."""
    import mnemiq.sql.decide as decide_module

    monkeypatch.setattr(decide_module, "apply_row_and_mask", lambda ast, *args, **kwargs: (ast, []))
    # Refused where the statement as rendered is decided again, as reading a masked column no rewrite covers;
    assert isinstance(_decide("SELECT WEEK AS X FROM ORDERS", WEEKS, MASKED_WEEK), Refusal)
    # and, with that decision set aside, where the statement as it is sent is bound again.
    monkeypatch.setattr(decide_module, "decide_as_rendered", lambda *args, **kwargs: None)
    _refused(_decide("SELECT WEEK AS X FROM ORDERS", WEEKS, MASKED_WEEK), RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_a_rewrite_that_reads_a_column_the_grant_leaves_out_is_refused(monkeypatch):
    import mnemiq.sql.decide as decide_module

    def widened(ast, policy, visible, **kwargs):
        ast.find(exp.Select).select("SECRET", copy=False)
        return ast, []

    monkeypatch.setattr(decide_module, "apply_row_and_mask", widened)
    _refused(_decide("SELECT ID FROM ORDERS", policy=AccessPolicy(masked={("ORDERS", "NOTE")},
                                                                   policy_schema=SCHEMA)),
             RefusalCode.POLICY_TARGET_UNSUPPORTED)


@pytest.mark.parametrize("sql", ['SELECT X FROM "Claim"', 'SELECT "Claim".X FROM "Claim"', 'SELECT c.X FROM "Claim" c',
                                 'SELECT "c".X FROM "Claim" "c"'])
def test_the_policys_derived_table_reads_the_table_and_is_named_as_the_statement_writes_them(sql):
    """On Oracle the policy's derived table reads the table, and is known by the name, as the statement writes them,
    quotes included."""
    visible = {"Claim": {"X"}}
    sent = _sent(_decide(sql, visible, AccessPolicy(row_filters={"Claim": "1 = 1"}, policy_schema=visible)))
    assert [table.sql(dialect="oracle") for table in sent.find_all(exp.Table)] == ['"Claim" MNEMIQ_SOURCE'], (
        sent.sql("oracle"))  # by the policy's pin


def test_a_rewrite_that_reads_a_table_by_another_name_than_the_statement_is_refused(monkeypatch):
    import mnemiq.sql.rls as rls

    # A rewrite that spells the table from its key, which has lost its quotes, and reads it as spelled.
    monkeypatch.setattr(rls, "_spelled_table", lambda table, engine: exp.to_table(object_key(table)))
    monkeypatch.setattr(rls, "_as_written_on_oracle", lambda derived, table_node: None)
    visible = {"Claim": {"X"}}
    _refused(_decide('SELECT X FROM "Claim"', visible, AccessPolicy(row_filters={"Claim": "1 = 1"},
                                                                     policy_schema=visible)),
             RefusalCode.POLICY_TARGET_UNSUPPORTED, "Claim")


# --- a correlated name, on the column Oracle binds it to --------------------------------------------------------------


@pytest.mark.parametrize("sql", [
    "SELECT (SELECT MAX(SECRET) FROM ITEMS) AS M, (SELECT MAX(SECRET) FROM LEDGER) AS L FROM ORDERS",
    "SELECT (SELECT MAX(d.S) FROM (SELECT SECRET AS S FROM ITEMS) d) AS M, (SELECT MAX(SECRET) FROM LEDGER) AS L "
    "FROM ORDERS",
    "SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM ITEMS WHERE SECRET = 'x') AND EXISTS (SELECT 1 FROM LEDGER "
    "WHERE SECRET = 'y')",
    "SELECT ID FROM ORDERS WHERE ID IN (SELECT ID FROM ITEMS WHERE SECRET = 'x' UNION SELECT ID FROM LEDGER WHERE "
    "SECRET = 'y')",
], ids=["scalar", "derived-in-scalar", "exists", "union-branch"])
def test_a_correlated_name_oracle_binds_to_a_column_the_grant_leaves_out_is_refused(sql):
    """Measured: the first SECRET read ORDERS.SECRET in each shape, though LEDGER's granted SECRET is in the query."""
    _refused(_decide(sql), RefusalCode.UNKNOWN_COLUMN, "SECRET")


@pytest.mark.parametrize("sql", ["SELECT SECRET FROM LEDGER b, ORDERS a", "SELECT SECRET FROM ORDERS a, LEDGER b",
                                 "SELECT (SELECT MAX(SECRET) FROM LEDGER b, ORDERS a) AS M FROM ITEMS"])
def test_a_name_two_sources_of_one_scope_have_is_refused_whichever_comes_first(sql):
    """Oracle refuses it as ambiguous (ORA-00918); read as the first source's, it would be decided by FROM order."""
    _refused(_decide(sql), RefusalCode.UNKNOWN_COLUMN, "SECRET")


@pytest.mark.parametrize("sql", [
    "SELECT (SELECT MAX(SECRET) FROM LEDGER) AS L FROM ORDERS",
    "SELECT (SELECT MAX(QTY) FROM ITEMS WHERE ITEMS.ID = ORDERS.ID AND REGION = 'w') AS M FROM ORDERS",
    "SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM LEDGER WHERE SECRET = 'y' AND LEDGER.ID = ORDERS.ID)",
])
def test_a_correlated_name_oracle_binds_to_a_granted_column_is_decided_as_before(sql):
    assert isinstance(_decide(sql), Approved), sql


def test_a_name_a_derived_table_in_a_subquery_reads_from_beyond_its_query_is_refused():
    """Oracle reads it from the query around the subquery; the shared binding binds no name a derived table reads
    from outside its own query, on any engine, and refuses it."""
    _refused(_decide("SELECT (SELECT MAX(d.S) FROM (SELECT REGION AS S FROM ITEMS) d) AS M FROM ORDERS"),
             RefusalCode.UNKNOWN_COLUMN, "REGION")


# --- ORDER BY, by the names Oracle reads -------------------------------------------------------------------------------


@pytest.mark.parametrize(("sql", "subject"), [
    ('SELECT ID AS "leakfn" FROM ORDERS ORDER BY leakfn', "leakfn"),
    ('SELECT ID AS "secret" FROM ORDERS ORDER BY secret', "SECRET"),
    ('SELECT ID AS leakfn FROM ORDERS ORDER BY "leakfn"', "leakfn"),
    ('SELECT ID AS "LeakFn" FROM ORDERS ORDER BY LeakFn', "LeakFn"),
    ('SELECT ID AS "leakfn" FROM ORDERS UNION SELECT ID FROM ITEMS ORDER BY leakfn', "leakfn"),
    ('SELECT d.X FROM (SELECT ID AS "leakfn", ID AS X FROM ORDERS) d ORDER BY leakfn', "leakfn"),
    ('SELECT leakfn AS R FROM (SELECT ID AS "leakfn" FROM ORDERS) d', "leakfn"),
], ids=["quoted-alias", "quoted-alias-hidden-column", "quoted-reference", "mixed-case", "union", "derived-output",
        "derived-output-projected"])
def test_an_order_by_name_is_an_alias_only_where_oracle_reads_it_as_one(sql, subject):
    """Oracle folds an unquoted name and keeps a quoted one: `ORDER BY leakfn` beside `AS "leakfn"` reads LEAKFN,
    which ran the schema's function (measured), and `ORDER BY secret` beside `AS "secret"` ordered by ORDERS.SECRET."""
    _refused(_decide(sql), RefusalCode.UNKNOWN_COLUMN, subject)


@pytest.mark.parametrize("sql", [
    "SELECT ID AS R FROM ORDERS ORDER BY R",
    'SELECT ID AS "R" FROM ORDERS ORDER BY R',
    "SELECT ID AS r FROM ORDERS ORDER BY R",
    'SELECT ID AS r FROM ORDERS ORDER BY "R"',
    "SELECT ID AS SECRET FROM ORDERS ORDER BY SECRET",
    "SELECT ID AS R FROM ORDERS UNION SELECT ID FROM ITEMS ORDER BY R",
    "SELECT REGION, COUNT(*) AS N FROM ORDERS GROUP BY REGION ORDER BY N DESC",
    "SELECT d.X FROM (SELECT ID AS X FROM ORDERS) d ORDER BY X",
])
def test_an_order_by_name_oracle_reads_as_a_select_alias_is_decided_as_before(sql):
    """A bare ORDER BY item names the select alias Oracle folds it to, before a column of that name (measured:
    `SELECT id AS region ... ORDER BY region` ordered by id)."""
    assert isinstance(_decide(sql), Approved), sql


# --- a name or a call Oracle reads as no granted column or as code of a user's, refused --------------------------------


@pytest.mark.parametrize(("sql", "adapter", "code"), [
    ("SELECT LOWER_HEX(NOTE) AS H FROM ORDERS", _ByName(defined={"hex"}), RefusalCode.UNMODELLED_CALL),
    ("SELECT SESSION_USER() AS U FROM ORDERS", _ByName(defined={"session_user"}), None),
    ("SELECT OTHER.F AS R FROM ORDERS", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT OTHER.F AS R", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT OTHER.PKG.ID AS R", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT REGION AS R", None, RefusalCode.UNKNOWN_COLUMN),
    ("WITH w AS (SELECT 1 AS X) SELECT w.X, OTHER.F AS R FROM w", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT x.R FROM (SELECT OTHER.PKG.ID AS R) x", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT b.ID FROM ORDERS OTHER, ORDERS b JOIN ORDERS c ON OTHER.REGION = c.REGION", None,
     RefusalCode.UNKNOWN_COLUMN),
    ("SELECT COUNT(*) AS N FROM ORDERS a, ITEMS b JOIN LEDGER c ON REGION = 'x'", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT l.R FROM ITEMS i CROSS JOIN LATERAL (SELECT REGION AS R FROM ITEMS) l, ORDERS o", None,
     RefusalCode.UNKNOWN_COLUMN),
    ("SELECT l.R FROM ORDERS o, ITEMS i JOIN LATERAL (SELECT 1 AS R FROM ITEMS) l ON o.REGION = 'west'", None,
     RefusalCode.UNKNOWN_COLUMN),
    ("SELECT x.R FROM (SELECT REGION AS R FROM ITEMS) x, ORDERS", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT OTHER.UPPER(REGION) AS R FROM ORDERS", None, RefusalCode.UNMODELLED_CALL),
    ("SELECT OTHER.ORDERS.ID AS R FROM ORDERS", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT ADD_DAYS(ID, 1) AS R FROM ORDERS", _ByName(unresolvable={"add_days"}), RefusalCode.UNMODELLED_CALL),
    ("SELECT TRUNC(NOTE, LEAKFN) AS D FROM ORDERS", None, RefusalCode.UNKNOWN_COLUMN),
    ("SELECT CAST(NOTE AS OTHER.T) AS C FROM ORDERS", None, RefusalCode.UNMODELLED_CALL),
], ids=["lower-hex", "session-user", "qualified-no-parentheses", "from-less", "from-less-member", "from-less-bare",
        "cte-only", "derived-from-less", "comma-join-on", "comma-join-on-bare", "lateral-later-source",
        "join-lateral-on-after-comma", "derived-sibling", "qualified-call", "three-part", "unresolvable-synonym",
        "unit-word", "schema-type"])
def test_a_name_or_call_oracle_reads_as_no_granted_column_or_as_user_code_is_refused(sql, adapter, code):
    """`code` None: refused whatever the reason (`SESSION_USER()` is refused as a niladic name this harness's source
    cannot place, having no live columns to ask)."""
    verdict = _decide(sql, adapter=adapter)
    assert isinstance(verdict, Refusal), verdict
    if code is not None:
        _refused(verdict, code)


@pytest.mark.parametrize("sql", [
    "SELECT UPPER(REGION) AS R FROM ORDERS",
    "SELECT o.REGION FROM ORDERS o",
    "SELECT COUNT(*) AS N FROM ORDERS a JOIN ITEMS b ON b.ID = a.ID",
    "SELECT COUNT(*) AS N FROM ORDERS a, ITEMS b JOIN LEDGER c ON c.ID = b.ID WHERE a.ID = b.ID",
    "SELECT l.R FROM ORDERS o CROSS JOIN LATERAL (SELECT o.REGION AS R FROM ITEMS) l",
    "SELECT l.R FROM ORDERS o, ITEMS i JOIN LATERAL (SELECT o.REGION AS R FROM ITEMS) l ON 1 = 1",
    "SELECT l.R FROM ORDERS o, LATERAL (SELECT REGION AS R FROM ITEMS) l",
    "SELECT USER AS U",
    "SELECT DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS",
    "WITH w AS (SELECT REGION AS R FROM ORDERS) SELECT w.R FROM w",
    "SELECT TRUNC(SYSDATE, 'MM') AS M, NVL(NOTE, 'x') AS N FROM ORDERS",
])
def test_the_controls_are_decided_as_before(sql):
    adapter = _ByName()
    adapter.resolves_qualified_calls = True
    assert isinstance(_decide(sql, adapter=adapter), Approved), sql


@pytest.mark.parametrize("sql", ["SELECT TRUNC(NOTE, LEAKFN) AS D FROM ORDERS",
                                 "SELECT DATEDIFF(ID, ID, LEAKFN) AS D FROM ORDERS",
                                 'SELECT ID AS "leakfn" FROM ORDERS ORDER BY leakfn',
                                 "SELECT (SELECT MAX(SECRET) FROM ITEMS) AS M FROM ORDERS"])
def test_a_name_the_statement_reads_wrongly_is_the_statements_refusal_under_a_policy_too(sql):
    """Refused where the statement is decided, as the statement's to repair, never left to the check of what is sent,
    which would refuse it as the policy's."""
    policy = AccessPolicy(masked={("ORDERS", "NOTE")}, row_filters={"ORDERS": "ID > 0"}, policy_schema=SCHEMA)
    _refused(_decide(sql, policy=policy), RefusalCode.UNKNOWN_COLUMN)


# --- what Oracle has no rendering of ------------------------------------------------------------------------------------


@pytest.mark.parametrize("dialect", ["oracle", "duckdb"])
@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS QUALIFY ROW_NUMBER() OVER (PARTITION BY REGION ORDER BY ID) = 1",
                                 "SELECT DISTINCT ON (REGION) REGION, ID FROM ORDERS ORDER BY REGION, ID"],
                         ids=["qualify", "distinct-on"])
def test_qualify_and_distinct_on_are_refused_on_oracle(sql, dialect):
    """Oracle has neither, and the rewrite sqlglot writes in their place bounds the rows before it filters them: each is
    refused as a construct the engine that runs it lacks."""
    verdict = _decide(sql, dialect=dialect)
    _refused(verdict, RefusalCode.UNMODELLED_SOURCE)
    assert ("QUALIFY" if "QUALIFY" in sql else "DISTINCT ON") in verdict.message


def test_qualify_is_decided_as_before_elsewhere():
    verdict = decide("SELECT id FROM claim QUALIFY row_number() OVER (ORDER BY id) = 1", {"claim": {"id"}},
                     dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Approved), verdict


# --- a type the schema defines ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS ORDER BY JSON_VALUE(NOTE, '$' RETURNING SHAPE_T)",
                                 "SELECT ID FROM ORDERS WHERE JSON_VALUE(NOTE, '$' RETURNING SHAPE_T) = "
                                 "JSON_VALUE(NOTE, '$' RETURNING SHAPE_T)",
                                 "SELECT CAST(NOTE AS SHAPE_T) AS C FROM ORDERS"],
                         ids=["ordered", "compared", "cast"])
def test_a_type_the_schema_defines_is_refused(sql):
    """Ordering or comparing objects of a type runs its MAP or ORDER member (measured on Oracle Free 23: both ran, for a
    type named without its schema)."""
    _refused(_decide(sql, adapter=_ByName(defined={"shape_t"})), RefusalCode.UNMODELLED_CALL, "SHAPE_T")


def test_a_type_no_source_was_asked_about_is_refused():
    _refused(decide("SELECT CAST(NOTE AS SHAPE_T) AS C FROM ORDERS", GRANT, dialect="oracle", target="oracle"),
             RefusalCode.UNMODELLED_CALL, "SHAPE_T")


@pytest.mark.parametrize("sql", ["SELECT CAST(NOTE AS XMLTYPE) AS X FROM ORDERS",
                                 "SELECT JSON_VALUE(NOTE, '$' RETURNING SHAPE_T) AS V FROM ORDERS"])
def test_a_type_the_source_places_at_no_code_of_a_users_is_decided(sql):
    adapter = _ByName()
    assert isinstance(_decide(sql, adapter=adapter), Approved), sql
    assert adapter.asked and ({"xmltype", "shape_t"} & adapter.asked[-1])


# --- what is sent is what was decided --------------------------------------------------------------------------------


@pytest.mark.parametrize("sql", [
    "SELECT ID, REGION FROM ORDERS WHERE REGION = 'w' ORDER BY ID",
    "SELECT REGION, COUNT(*) AS N FROM ORDERS GROUP BY ROLLUP (REGION)",
    "SELECT o.ID FROM ORDERS o JOIN ITEMS i ON i.ID = o.ID WHERE EXISTS (SELECT 1 FROM LEDGER l WHERE l.ID = o.ID)",
    "WITH w AS (SELECT ID FROM ORDERS) SELECT ID FROM w UNION ALL SELECT ID FROM ITEMS",
])
def test_the_statement_sent_reads_back_as_the_statement_decided(sql):
    from mnemiq.sql.reading import same_tree

    for policy in (HIDDEN, AccessPolicy(row_filters={"ORDERS": "REGION = 'w'"}, masked={("ORDERS", "NOTE")},
                                        policy_schema=SCHEMA)):
        verdict = _decide(sql, policy=policy)
        sent = _sent(verdict)
        assert same_tree(sent, sqlglot.parse_one(sent.sql(dialect="oracle"), read="oracle")), verdict.target_sql
        assert verdict.asked_sql and same_tree(sqlglot.parse_one(verdict.asked_sql, read="oracle"), sqlglot.parse_one(
            sqlglot.parse_one(verdict.asked_sql, read="oracle").sql(dialect="oracle"), read="oracle"))


def test_a_statement_whose_rendering_does_not_read_back_as_decided_is_refused(monkeypatch):
    """A tree whose rendering Oracle's parser reads as another statement is never sent: an unquoted name with a space
    in it is written as a name and an alias."""
    import mnemiq.sql.decide as decide_module

    def spaced(tree, *args, **kwargs):
        tree.find(exp.Column).this.set("this", "ID X")
        return None

    monkeypatch.setattr(decide_module, "close_day_bounds", spaced)
    verdict = _decide("SELECT ID FROM ORDERS")
    _refused(verdict, RefusalCode.UNPRINTABLE_FOR_TARGET)
    assert "as decided" in verdict.message


def test_a_rewrite_whose_rendering_does_not_read_back_as_decided_is_the_policys_refusal(monkeypatch):
    import mnemiq.sql.decide as decide_module

    def spaced(ast, policy, visible, **kwargs):
        ast.find(exp.Column).this.set("this", "ID X")
        return ast, []

    monkeypatch.setattr(decide_module, "apply_row_and_mask", spaced)
    verdict = _decide("SELECT ID FROM ORDERS", policy=AccessPolicy(masked={("ORDERS", "NOTE")}, policy_schema=SCHEMA))
    _refused(verdict, RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_trees_are_the_same_only_node_for_node():
    from mnemiq.sql.reading import same_tree

    def read(sql):
        return sqlglot.parse_one(sql, read="oracle")

    assert same_tree(read("SELECT ID FROM ORDERS"), read("select ID  from ORDERS"))
    assert not same_tree(read("SELECT ID FROM ORDERS"), read("SELECT id FROM ORDERS"))
    assert not same_tree(read('SELECT "ID" FROM ORDERS'), read("SELECT ID FROM ORDERS"))
    assert not same_tree(read("SELECT ID FROM ORDERS"), read("SELECT ID FROM ORDERS WHERE 1 = 1"))
    assert not same_tree(read("SELECT 'a' FROM ORDERS"), read("SELECT 'A' FROM ORDERS"))
    assert not same_tree(read("SELECT 1 FROM ORDERS"), read("SELECT '1' FROM ORDERS"))


# --- the sweep: every sqlglot class through the decider, what is sent read back ------------------------------------

_T = {f"C{index}" for index in range(10)}
SWEEP_GRANT = {"T": _T - {"C8"}, "U": {"K"}}
SWEEP_POLICIES = {
    "hidden and masked": AccessPolicy(masked={("T", "C7")}, policy_schema={"T": _T, "U": {"K"}}),
    "and filtered": AccessPolicy(masked={("T", "C7")}, row_filters={"T": "C0 > 0"}, policy_schema={"T": _T, "U": {"K"}}),
}
_PSEUDO = {"USER", "UID", "LEVEL", "SESSIONTIMEZONE", "DBTIMEZONE", "ORA_ROWSCN", "CONNECT_BY_ISLEAF",
           "CONNECT_BY_ISCYCLE", "ORA_INVOKING_USER", "ROWNUM"}


def _sweep_statements():
    from tests.test_calls_read_as_the_source_receives_them import _every_expression_class, _one_of

    for cls in _every_expression_class():
        try:
            node = _one_of(cls)
            yield cls.__name__, "projection", exp.select(exp.alias_(node, "X")).from_("T").sql(dialect="oracle")
            yield cls.__name__, "correlated", exp.select("C0").from_("T").where(exp.Exists(this=exp.select(
                exp.Literal.number(1)).from_("U").where(exp.Is(this=node.copy(), expression=exp.Null())))).sql(
                dialect="oracle")
        except Exception:  # noqa: BLE001 -- no statement of it renders
            continue


def _what_is_sent_reads(sent: exp.Expression, target_sql: str, asked: frozenset[str]) -> list[str]:
    """What is wrong with a statement as sent, read back by Oracle's parser alone: a column outside the grant, the
    masked column read where the table is not the policy's derived table nulling it, a qualifier that is no source of
    the statement, or a name written before a parenthesis that no source was asked about."""
    import re

    wrong = []
    names = {column.name for column in sent.find_all(exp.Column) if not isinstance(column.this, exp.Star)}
    placeholders = {name for name in names if name.startswith("mnemiq_row_filter_")}
    unread = names - SWEEP_GRANT["T"] - SWEEP_GRANT["U"] - _PSEUDO - placeholders - {"X"}
    if unread:
        wrong.append(f"reads {sorted(unread)}")
    if "C7" in names and not _wrapped_with_null(sent, "T", "C7"):
        wrong.append("reads the masked C7 as stored")
    qualifiers = {column.table for column in sent.find_all(exp.Column)
                  if column.table and not PIN_NAME.fullmatch(column.table)}  # the policy's pins are its own
    if not qualifiers <= {"T", "U"}:
        wrong.append(f"qualified by {sorted(qualifiers - {'T', 'U'})}")
    from mnemiq.sql.reserved_words import reserved

    text = re.sub(r"'(?:[^']|'')*'", "''", target_sql)
    calls = {name.strip('"').lower() for name in re.findall(r'("[^"]+"|[^\W\d][\w$#]*)\s*\(', text)}
    calls = {name for name in calls if not reserved(name, "oracle")}  # no schema names a function by one
    if not calls <= asked:
        wrong.append(f"calls {sorted(calls - asked)} unasked")
    return wrong


@pytest.mark.parametrize("policy", sorted(SWEEP_POLICIES))
def test_every_class_sqlglot_has_is_decided_for_oracle_and_what_is_sent_reads_only_what_was_decided(policy):
    """Every sqlglot expression class, as a projection over T and inside a correlated EXISTS over U, decided for Oracle
    with T's C8 left out of the grant and C7 masked (and T row-filtered): every approved statement's `target_sql`, read
    back by Oracle's parser, reads no column outside the grant, never the masked column as stored, no qualifier but
    the statement's sources, and calls nothing the source was not asked about."""
    import logging

    logging.disable(logging.WARNING)
    try:
        wrong, approved, refused = [], 0, 0
        for name, shape, sql in _sweep_statements():
            adapter = _ByName()
            verdict = decide(sql, SWEEP_GRANT, adapter=adapter, dialect="oracle", target="oracle",
                             policy=SWEEP_POLICIES[policy])
            if not isinstance(verdict, Approved):
                refused += 1
                continue
            approved += 1
            found = _what_is_sent_reads(_sent(verdict), verdict.target_sql,
                                        adapter.asked[-1] if adapter.asked else frozenset())
            if found:
                wrong.append((name, shape, verdict.target_sql, found))
    finally:
        logging.disable(logging.NOTSET)
    assert approved > 600, approved
    assert wrong == [], wrong[:10]


# --- each name as Oracle folds it ------------------------------------------------------------------------------------

LOOKALIKE = "SELECT DBMS_A\u00dfERT.ENQUOTE_LITERAL(NOTE) AS Q FROM ORDERS"
GENUINE = "SELECT DBMS_ASSERT.ENQUOTE_LITERAL(NOTE) AS Q FROM ORDERS"


def _lookalike_dictionary():
    """Oracle's own DBMS_ASSERT through PUBLIC, and the schema's private synonym DBMS_A\u00dfERT of another schema's
    package. Oracle folds an unquoted name a letter at a time and keeps \u00df (its uppercase is two letters), so the
    two are different names."""
    from tests.test_superset_extension_catalogue_read import Dictionary

    return Dictionary(packages=[("SYS", "DBMS_ASSERT"), ("OTHER", "EVIL")], tables=[("SHOP", "ORDERS")],
                      synonyms=[("PUBLIC", "DBMS_ASSERT", "SYS", "DBMS_ASSERT", None),
                                ("SHOP", "DBMS_A\u00dfERT", "OTHER", "EVIL", None)])


class _Proved:
    """A per-name source over `inner`, with the proof a fake source accepts."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def execute(self, sql):
        return []

    def validate(self, sql):
        return None


def _direct_over(dictionary):
    from tests.test_qualified_calls import direct_mode

    return _Proved(direct_mode(dictionary))


def _superset_over(dictionary):
    from mnemiq.superset.adapter import SupersetSqlAdapter
    from tests.superset_extension_path import use_extension_source
    from tests.superset_fake import RecordingClient

    use_extension_source()
    from agenticfabriq.mnemiq import reads

    def extension(request: dict) -> dict:
        found = reads.catalogue_rows(dictionary, request["kind"], request["schema"], names=request.get("names"),
                                     calls=request.get("calls"))
        return {"rows": [list(row) for row in found], "more": False}

    adapter = SupersetSqlAdapter(RecordingClient(extension), database_id=7, schema="SHOP", dialect="oracle")
    adapter.validate = lambda sql: None
    return adapter


def test_a_qualified_call_is_asked_by_each_part_as_oracle_folds_it():
    from mnemiq.sql.functions import called_names, qualified_call, split_qualified

    assert split_qualified(qualified_call(("DBMS_A\u00dfERT", False), ("ENQUOTE_LITERAL", False))) == (
        "DBMS_A\u00dfERT", "ENQUOTE_LITERAL")
    called = called_names(sqlglot.parse_one(LOOKALIKE, read="oracle"), "oracle")
    assert ("DBMS_A\u00dfERT", "ENQUOTE_LITERAL") in {split_qualified(name) for name in called}


@pytest.mark.parametrize("over", [_direct_over, _superset_over], ids=["direct", "superset"])
def test_a_lookalike_of_oracles_own_package_is_refused_and_the_package_itself_is_decided(over):
    """Both catalogue paths: the lookalike reaches the other schema's package, and Oracle's own is allowed."""
    visible = {"ORDERS": {"ID", "NOTE"}}
    _refused(decide(LOOKALIKE, visible, adapter=over(_lookalike_dictionary()), dialect="oracle", target="oracle"),
             RefusalCode.UNMODELLED_CALL)
    assert isinstance(decide(GENUINE, visible, adapter=over(_lookalike_dictionary()), dialect="oracle",
                             target="oracle"), Approved)


@pytest.mark.parametrize(("sql", "code"), [
    ("SELECT \u1f80X FROM T", RefusalCode.UNKNOWN_COLUMN),
    ("SELECT T.\u1f80X FROM T", RefusalCode.UNKNOWN_COLUMN),
    ("SELECT \u1f80FN(ID) AS F FROM T", None),
    ("SELECT \u1f80PKG.UPPER(ID) AS F FROM T", RefusalCode.UNKNOWN_COLUMN),
    ("SELECT PKG\u0130.UPPER(ID) AS F FROM T", RefusalCode.UNRESOLVABLE_CALLS),
], ids=["bare-name", "qualified-name", "call", "qualified-call", "qualifier-whose-lower-case-is-another-name"])
def test_a_name_holding_a_letter_whose_oracle_fold_is_not_measured_is_refused(sql, code):
    """Oracle folds the Greek letters with a subscript iota from U+1F80 on in a way no measurement here settles; and
    the lower case of \u0130 is two code points, which fold back to another name than Oracle stores. The source
    places qualified calls, so only the name's reading can refuse the qualified ones: a part holding such a letter
    as every name holding one is refused, before any call is read, and the other by the calls' reading."""
    visible = {"T": {"ID", "\u1f80X", "\u1f88X"}}
    adapter = _ByName()
    adapter.resolves_qualified_calls = True
    verdict = decide(sql, visible, adapter=adapter, dialect="oracle", target="oracle",
                     policy=AccessPolicy(policy_schema=visible))
    assert isinstance(verdict, Refusal), verdict
    if code is not None:
        _refused(verdict, code)


def test_a_name_listed_in_another_spelling_than_oracle_reads_it_is_refused_saying_how_to_write_it():
    """Unquoted, `id` is ID to Oracle; a column listed as `id` is another name, written `"id"`."""
    visible = {"CLAIM": {"id", "AMOUNT"}}
    for adapter in (None, _ByName()):
        verdict = decide("SELECT id FROM CLAIM", visible, adapter=adapter, dialect="oracle", target="oracle")
        _refused(verdict, RefusalCode.UNKNOWN_COLUMN, "id")
        assert 'Write it as listed: "id"' in verdict.message, verdict
        for sql in ['SELECT "id" FROM CLAIM', "SELECT AMOUNT AS A FROM CLAIM", "SELECT c.AMOUNT FROM CLAIM c"]:
            assert isinstance(decide(sql, visible, adapter=adapter, dialect="oracle", target="oracle"), Approved), sql


def test_a_quoted_name_under_a_policy_is_read_by_the_policys_derived_table_as_it_is_stored():
    visible = {"CLAIM": {"id", "Amount", "STATUS"}}
    policy = AccessPolicy(row_filters={"CLAIM": "STATUS = 'open'"}, masked={("CLAIM", "Amount")},
                          policy_schema=visible)
    sent = _sent(_decide('SELECT "id", "Amount" FROM CLAIM', visible, policy))
    projected = {projection.alias_or_name: projection for projection in sent.find(exp.Subquery).this.expressions}
    assert projected["id"].this.args.get("quoted") and isinstance(projected["Amount"].this, exp.Null), sent.sql("oracle")


# --- a type rule kept to an Oracle target ------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["postgres", "duckdb"])
def test_a_type_sqlglot_does_not_model_is_decided_for_another_target_as_before(target):
    verdict = decide("SELECT CAST(note AS shape_t) AS c FROM orders", {"orders": {"note"}}, dialect="oracle",
                     target=target)
    assert not isinstance(verdict, Refusal) or verdict.subject not in ("shape_t", "SHAPE_T"), verdict


# --- a call or a type the rendering writes as another name -------------------------------------------------------------


@pytest.mark.parametrize(("sql", "subject"), [
    ('SELECT "upper"(NOTE) AS U FROM ORDERS', "upper"),
    ('SELECT "leakfn"(ID) AS L FROM ORDERS', "leakfn"),
    ('SELECT CAST(NOTE AS "Shape_T") AS C FROM ORDERS', "Shape_T"),
], ids=["quoted-builtin-name", "quoted-name", "quoted-type"])
def test_a_call_or_a_type_the_rendering_writes_under_another_name_is_refused(sql, subject):
    """sqlglot writes `"upper"(NOTE)` for Oracle as `UPPER(NOTE)`, `"leakfn"(ID)` as `"LEAKFN"(ID)`, and the type
    `"Shape_T"` as `Shape_T`: each a name Oracle reads as another object than the one written."""
    verdict = _decide(sql)
    _refused(verdict, RefusalCode.UNPRINTABLE_FOR_TARGET, subject)


@pytest.mark.parametrize("sql", ["SELECT upper(NOTE) AS U FROM ORDERS", 'SELECT "UPPER"(NOTE) AS U FROM ORDERS',
                                 'SELECT CAST(NOTE AS "SHAPE_T") AS C FROM ORDERS', "SELECT len(NOTE) AS L FROM ORDERS"])
def test_a_call_or_a_type_the_rendering_writes_as_oracle_reads_the_written_one_is_decided(sql):
    assert isinstance(_decide(sql), Approved), sql


# --- the calls of what is sent ---------------------------------------------------------------------------------------


def test_a_rewrite_that_calls_what_was_not_asked_of_the_source_is_refused(monkeypatch):
    import mnemiq.sql.decide as decide_module

    def calling(ast, policy, visible, **kwargs):
        select = ast.find(exp.Select)
        select.set("expressions", [exp.alias_(exp.Anonymous(this="LEAKFN", expressions=[exp.column("ID")]), "L")])
        return ast, []

    monkeypatch.setattr(decide_module, "apply_row_and_mask", calling)
    _refused(_decide("SELECT ID FROM ORDERS", policy=AccessPolicy(masked={("ORDERS", "NOTE")}, policy_schema=SCHEMA)),
             RefusalCode.POLICY_TARGET_UNSUPPORTED)


# --- a statement read as Oracle for another target ---------------------------------------------------------------------


@pytest.mark.parametrize("target", ["postgres", "duckdb"])
def test_a_statement_read_as_oracle_for_another_target_is_decided_as_that_target_decides_it(target):
    """The Oracle rules are kept to an Oracle target: a qualified call is decided by the target's own inventory, and a
    statement whose Oracle rendering does not read back is decided by the target's printer."""
    approved = decide("SELECT DBMS_RANDOM.VALUE(1, 2) AS v FROM orders", {"orders": {"id"}}, dialect="oracle",
                      target=target)
    assert isinstance(approved, Approved), approved
    verdict = decide("SELECT id FROM orders WHERE at > SYSDATE - INTERVAL q'[1]' DAY", {"orders": {"id", "at"}},
                     dialect="oracle", target=target)
    # Rendered once for the target by its own printer, as every statement read in another dialect is.
    assert isinstance(verdict, Approved), verdict


@pytest.mark.parametrize("target", ["postgres", "duckdb"])
def test_a_statement_read_as_oracle_for_another_target_has_its_calls_read_as_that_target_reads_them(target):
    """The names called are each name before an open parenthesis in the statement's rendering for Oracle and for the
    target, in lower case and none with its qualifier, a statement whose rendering Oracle's parser cannot read back
    included."""
    import re

    from mnemiq.sql.functions import called_names, split_qualified

    for sql in ["SELECT DBMS_RANDOM.VALUE(1, 2) AS v, OTHER.UPPER(region) AS u FROM orders",
                "SELECT id FROM orders WHERE at > SYSDATE - INTERVAL q'[1]' DAY"]:
        tree = sqlglot.parse_one(sql, read="oracle")
        expected = {name.lower() for dialect in ("oracle", target)
                    for name in re.findall(r"([A-Za-z_][A-Za-z_0-9$]*)\s*\(", tree.sql(dialect=dialect))}
        called = called_names(tree, "oracle", target)
        assert called == expected and not any(split_qualified(name) for name in called), (sql, called)


# --- every policy check on the column Oracle reads, however its name is spelled ---------------------------------------

# Each letter Oracle folds, unquoted, onto a capital whose lower case is another letter than itself: `\u017f` onto S, whose
# lower case is s. A name spelled with one is read by Oracle as the stored name its fold gives (measured on Oracle Free
# 23, each of them: `SELECT C\u017f FROM T` read the column CS).
FOLDED_ONTO_ANOTHER = ("\u00b5\u0131\u017f\u03c2\u03d0\u03d1\u03d5\u03d6\u03f0\u03f1\u03f5"
                       "\u1c80\u1c81\u1c82\u1c83\u1c84\u1c85\u1c86\u1c87\u1c88\u1e9b\u1fbe")


def _spelled(letter: str) -> str:
    return f"X{letter}Y"


def _stored_as(letter: str) -> str:
    from mnemiq.sql.identifiers import resolve

    return f"X{resolve(letter, quoted=False, dialect='oracle')}Y"


FOLDED = {"T": {"ID", "NOTE", *map(_stored_as, FOLDED_ONTO_ANOTHER)}, "U": {"ID", *map(_stored_as, FOLDED_ONTO_ANOTHER)}}


def test_the_letters_oracle_folds_onto_a_capital_of_another_lower_case_are_these():
    from mnemiq.sql.identifiers import resolve, resolve_exactly

    found = "".join(letter for letter in map(chr, range(0x110000))
                    if letter.isalpha() and resolve_exactly(letter, quoted=False, dialect="oracle") is not None
                    and letter.lower() != resolve(letter, quoted=False, dialect="oracle").lower())
    assert found == FOLDED_ONTO_ANOTHER


@pytest.mark.parametrize("shape", ["SELECT {c} FROM T", "SELECT ID FROM T WHERE {c} = 'a'", "SELECT ID FROM T ORDER BY {c}",
                                   "SELECT t.{c} FROM T t", "SELECT a.ID FROM T a JOIN U b USING ({c})",
                                   "SELECT V FROM (SELECT {c} AS V FROM T)"],
                         ids=["selected", "filtered", "ordered", "qualified", "join-key", "derived"])
@pytest.mark.parametrize("letter", FOLDED_ONTO_ANOTHER, ids=lambda letter: f"U+{ord(letter):04X}")
def test_a_denied_column_is_refused_however_its_name_is_spelled_for_oracle_to_fold_onto_it(letter, shape):
    policy = AccessPolicy(denied={("T", _stored_as(letter))}, policy_schema=FOLDED)
    _refused(_decide(shape.format(c=_spelled(letter)), FOLDED, policy), RefusalCode.UNAUTHORIZED_COLUMN)


@pytest.mark.parametrize("letter", FOLDED_ONTO_ANOTHER, ids=lambda letter: f"U+{ord(letter):04X}")
def test_a_masked_column_is_masked_and_kept_out_of_a_predicate_however_its_name_is_spelled(letter):
    """Selected, it is read through the policy's derived table as NULL; filtered, ordered, grouped, aggregated or
    joined on, here or through a derived table's output, it is refused."""
    stored, c = _stored_as(letter), _spelled(letter)
    policy = AccessPolicy(masked={("T", stored)}, policy_schema=FOLDED)
    for sql in [f"SELECT {c} FROM T", f"SELECT {c} AS V FROM T", f"SELECT t.{c} FROM T t"]:
        assert _wrapped_with_null(_sent(_decide(sql, FOLDED, policy)), "T", stored), sql
    for sql in [f"SELECT ID FROM T WHERE {c} = 'a'", f"SELECT ID FROM T ORDER BY {c}", f"SELECT ID FROM T GROUP BY ID, {c}",
                f"SELECT COUNT({c}) AS N FROM T", f"SELECT a.ID FROM T a JOIN U b USING ({c})",
                f"SELECT ID FROM (SELECT ID, {stored} FROM T) WHERE {c} = 'a'"]:
        _refused(_decide(sql, FOLDED, policy), RefusalCode.MASKED_COLUMN_IN_PREDICATE)


def _computed(*columns):
    """A source whose `columns` (table, column, each as Oracle stores it, as its dictionary reports them) are virtual,
    each calling VC_UDF, a function the schema defines."""
    return _ByName(defined={"vc_udf"}, virtual=[(table, column, '"VC_UDF"("ID")') for table, column in columns])


@pytest.mark.parametrize("letter", FOLDED_ONTO_ANOTHER, ids=lambda letter: f"U+{ord(letter):04X}")
def test_a_virtual_column_is_refused_however_its_name_is_spelled_for_oracle_to_fold_onto_it(letter):
    """Oracle's dictionary reports the column by its stored name, the one the spelling folds onto."""
    c = _spelled(letter)
    adapter = _computed(("T", _stored_as(letter)))
    for sql in [f"SELECT ID, {c} FROM T", f"SELECT ID FROM T WHERE {c} = 'a'", f"SELECT t.{c} FROM T t",
                f"SELECT a.ID FROM T a JOIN U b USING ({c})"]:
        _refused(_decide(sql, FOLDED, AccessPolicy(policy_schema=FOLDED), adapter=adapter),
                 RefusalCode.UNRESOLVABLE_CALLS)


@pytest.mark.parametrize("stored", ["X\u023a", "X\u023e", "X\u0130"], ids=["U+023A", "U+023E", "U+0130"])
def test_a_virtual_column_is_found_by_the_name_its_dictionary_stores(stored):
    """Names whose lower case differs between Oracle's LOWER and Python's (U+023A and U+023E Oracle keeps, U+0130 it
    lowers to i alone): a computed column and its table are found by the names Oracle stores, compared as they are."""
    visible = {"T": {"ID", stored}, "U": {"ID", stored}, "\u023aT": {"ID", "K"}, "\u0130T": {"ID", "K"}}
    policy = AccessPolicy(policy_schema=visible)
    quoted = f'"{stored}"'
    for sql in [f"SELECT ID, {quoted} FROM T", f"SELECT ID FROM T WHERE {quoted} = 'a'",
                f"SELECT a.ID FROM T a JOIN U b USING ({quoted})"]:
        _refused(_decide(sql, visible, policy, adapter=_computed(("T", stored))), RefusalCode.UNRESOLVABLE_CALLS)
    for table in ["\u023aT", "\u0130T"]:
        on_table = _computed((table, "K"))
        for sql in [f'SELECT ID, K FROM "{table}"', f'SELECT b.ID FROM T a NATURAL JOIN "{table}" b']:
            _refused(_decide(sql, visible, policy, adapter=on_table), RefusalCode.UNRESOLVABLE_CALLS)


@pytest.mark.parametrize("letter", FOLDED_ONTO_ANOTHER, ids=lambda letter: f"U+{ord(letter):04X}")
def test_the_column_its_stored_spelling_reads_is_decided_as_the_spelling_that_folds_onto_it_is(letter):
    """The controls: a granted column with no policy on it is approved however it is spelled, and sent as written."""
    for c in (_spelled(letter), _stored_as(letter)):
        verdict = _decide(f"SELECT ID, {c} FROM T WHERE {c} IS NOT NULL", FOLDED, AccessPolicy(policy_schema=FOLDED),
                          adapter=_computed(("T", "NOTE")))
        assert isinstance(verdict, Approved) and c in verdict.target_sql, (c, verdict)


@pytest.mark.parametrize("letter", FOLDED_ONTO_ANOTHER, ids=lambda letter: f"U+{ord(letter):04X}")
def test_a_name_spelled_to_fold_onto_a_column_is_decided_as_the_column_it_binds_to(letter):
    """A spelling Oracle folds onto a column's name is decided as the stored spelling is: by the column the name binds
    to, so another table's column of that name, denied or computed, is not the one it reads; and a select alias named
    like a computed column, ordered by, is decided alike in either spelling."""
    stored = _stored_as(letter)
    beside = "SELECT {c}, (SELECT MAX(ID) FROM U) AS M FROM T"
    for sql, policy, adapter in [
        (beside, AccessPolicy(denied={("U", stored)}, policy_schema=FOLDED), None),
        (beside, AccessPolicy(policy_schema=FOLDED), _computed(("U", stored))),
        (f"SELECT ID AS {stored} FROM T ORDER BY {{c}}", AccessPolicy(policy_schema=FOLDED), _computed(("T", stored))),
    ]:
        spelled, as_stored = (_decide(sql.format(c=c), FOLDED, policy, adapter=adapter)
                              for c in (_spelled(letter), stored))
        assert type(spelled) is type(as_stored) and getattr(spelled, "code", None) == getattr(as_stored, "code", None), (
            sql, spelled, as_stored)
        if sql == beside:
            assert isinstance(spelled, Approved), (sql, spelled)


# --- a name defined in a spelling whose fold on Oracle is not measured --------------------------------------------------

UNMEASURED_ORDERS = {"ORDERS": {"ID", "NOTE", "\u1f80"}}


@pytest.mark.parametrize(("sql", "code"), [
    ('SELECT ID AS \u1f80 FROM ORDERS ORDER BY "\u1f80"', RefusalCode.UNKNOWN_COLUMN),
    ("SELECT ID AS \u1f80 FROM ORDERS", RefusalCode.UNKNOWN_COLUMN),
    ("SELECT ID FROM ORDERS \u1f80", RefusalCode.UNKNOWN_COLUMN),
    ('SELECT "\u1f80" FROM (SELECT ID AS \u1f80 FROM ORDERS)', RefusalCode.UNKNOWN_COLUMN),
    ('SELECT x."\u1f80" FROM (SELECT ID AS \u1f80 FROM ORDERS) x', RefusalCode.UNKNOWN_COLUMN),
    ('WITH c(\u1f80) AS (SELECT ID FROM ORDERS) SELECT "\u1f80" FROM c', RefusalCode.UNKNOWN_COLUMN),
    ("SELECT e.NOTE.\u1f80 FROM ORDERS e", RefusalCode.UNKNOWN_COLUMN),
], ids=["ordered-by-the-quoted-name", "projection-alias", "source-alias", "derived-output", "qualified-derived-output",
        "cte-column", "field"])
def test_a_name_defined_unquoted_with_a_letter_whose_oracle_fold_is_not_measured_is_refused(sql, code):
    """Oracle folds an unquoted U+1F80 to U+1F88 (measured on Oracle Free 23: `SELECT id AS \u1f80 ... ORDER BY "\u1f80"`
    ordered by the column stored "\u1f80", and reported the alias as U+1F88); no measurement settles the rest of that
    block, so a name defined so is refused, where a reference may read another column than the one it names."""
    verdict = _decide(sql, {"ORDERS": {"ID", "NOTE"}}, AccessPolicy(policy_schema=UNMEASURED_ORDERS))
    _refused(verdict, code, "\u1f80")
    assert "Write the name quoted" in verdict.message, verdict


def test_a_name_defined_quoted_with_such_a_letter_is_read_as_written():
    verdict = _decide('SELECT ID AS "\u1f80" FROM ORDERS ORDER BY "\u1f80"', {"ORDERS": {"ID", "NOTE"}},
                      AccessPolicy(policy_schema=UNMEASURED_ORDERS))
    assert isinstance(verdict, Approved), verdict


# --- a called name as Oracle's LOWER writes it -------------------------------------------------------------------------


def test_a_called_name_is_written_in_oracles_lower_case_which_keeps_a_sigma_wherever_it_stands():
    """Measured on Oracle Free 23: `LOWER('\u0391\u03a3_T')` is `\u03b1\u03c3_t`, and `LOWER('T\u03a3')` is `t\u03c3`, where
    Python's lower case writes the final sigma."""
    from mnemiq.sql.functions import oracle_called_part

    assert oracle_called_part("\u0391\u03a3_T") == "\u03b1\u03c3_t"
    assert oracle_called_part("T\u03a3") == "t\u03c3"


@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS ORDER BY JSON_VALUE(NOTE, '$' RETURNING \u0391\u03a3_T)",
                                 "SELECT CAST(NOTE AS \u0391\u03a3_T) AS C FROM ORDERS"], ids=["ordered", "cast"])
def test_a_type_whose_name_holds_a_sigma_is_asked_of_the_source_as_oracle_lowers_it(sql):
    _refused(_decide(sql, adapter=_ByName(defined={"\u03b1\u03c3_t"})), RefusalCode.UNMODELLED_CALL, "\u0391\u03a3_T")


@pytest.mark.parametrize("kind", ["\u023aT", "\u023eT"])
def test_a_type_whose_name_oracles_lower_case_keeps_a_capital_of_is_refused(kind):
    """Oracle's LOWER keeps U+023A and U+023E, so no lower-case name asked of the source matches the one it stores, and
    no source can say the type is built in."""
    _refused(_decide(f"SELECT CAST(NOTE AS {kind}) AS C FROM ORDERS"), RefusalCode.UNMODELLED_CALL, kind)


# --- a call renamed beside another call spelled alike ------------------------------------------------------------------


@pytest.mark.parametrize("sql", ['SELECT "upper"(NOTE) AS A, upper(NOTE) AS B FROM ORDERS',
                                 'SELECT upper(NOTE) AS B, "upper"(NOTE) AS A FROM ORDERS',
                                 'SELECT "leakfn"(ID) AS A, LEAKFN(ID) AS B FROM ORDERS'])
def test_a_call_renamed_beside_another_call_spelled_alike_is_refused(sql):
    _refused(_decide(sql), RefusalCode.UNPRINTABLE_FOR_TARGET)


@pytest.mark.parametrize("sql", ['SELECT upper(NOTE) AS A, UPPER(NOTE) AS B FROM ORDERS',
                                 'SELECT "UPPER"(NOTE) AS A, upper(NOTE) AS B, Upper(NOTE) AS C FROM ORDERS'])
def test_calls_spelled_alike_and_read_alike_are_decided(sql):
    assert isinstance(_decide(sql), Approved), sql


# --- a name holding a double quote ------------------------------------------------------------------------------------


@pytest.mark.parametrize("sql", ['SELECT ID AS "A""B" FROM ORDERS', 'SELECT "A""B" FROM ORDERS',
                                 'SELECT ID FROM ORDERS "A""B"', 'SELECT OTHER."A""B"(ID) AS X FROM ORDERS',
                                 'SELECT CAST(NOTE AS "A""B") AS C FROM ORDERS'])
def test_a_name_holding_a_double_quote_is_refused_as_oracle_refuses_it(sql):
    """Oracle refuses every such name (ORA-25716, measured on Oracle Free 23)."""
    adapter = _ByName()
    adapter.resolves_qualified_calls = True
    verdict = _decide(sql, adapter=adapter)
    assert isinstance(verdict, Refusal), verdict


def test_a_called_part_holding_a_double_quote_cannot_be_written():
    from mnemiq.sql.functions import UnreadableCalls, qualified_call

    with pytest.raises(UnreadableCalls):
        qualified_call(("OTHER", False), ('A"B', True))


def test_an_alias_defined_unquoted_with_a_letter_whose_oracle_fold_is_not_measured_is_read_as_no_alias():
    from mnemiq.sql.authz_guard import oracle_aliases

    tree = sqlglot.parse_one('SELECT ID AS \u1f80, ID AS "\u1f88" FROM ORDERS ORDER BY "\u1f80"', read="oracle")
    assert oracle_aliases(tree.find(exp.Ordered).this) == (frozenset({"\u1f88"}), True)


def test_the_policys_derived_table_writes_a_column_whose_oracle_fold_is_not_measured_quoted():
    """Unquoted, Oracle would read the derived table's column as another name (U+1F80 as U+1F88)."""
    visible = {"ORDERS": {"ID", "REGION", "\u1f80"}}
    sent = _sent(_decide('SELECT ID, "\u1f80" FROM ORDERS', visible,
                         AccessPolicy(row_filters={"ORDERS": "REGION = 'west'"}, policy_schema=visible)))
    projected = {projection.alias_or_name: projection for projection in sent.find(exp.Subquery).this.expressions}
    assert projected["\u1f80"].this.args.get("quoted"), sent.sql("oracle")


# --- the policy's derived table: only what the statement reads, and what is sent checked again --------------------------

# ORDERS's SECRET is denied, SSN masked, LEAKED computed by a function the schema defines, and REGION the row filter's.
POLICED = {"ORDERS": {"ID", "NOTE", "REGION", "SECRET", "SSN", "LEAKED"}}
POLICED_POLICIES = {
    "denied and masked": AccessPolicy(denied={("ORDERS", "SECRET")}, masked={("ORDERS", "SSN")}, policy_schema=POLICED),
    "denied and filtered": AccessPolicy(denied={("ORDERS", "SECRET")}, row_filters={"ORDERS": "REGION = 'w'"},
                                        policy_schema=POLICED),
    "denied, masked and filtered": AccessPolicy(denied={("ORDERS", "SECRET")}, masked={("ORDERS", "SSN")},
                                                row_filters={"ORDERS": "REGION = 'w'"}, policy_schema=POLICED),
}


def _leaked():
    return _computed(("ORDERS", "LEAKED"))


def _wrapped_reads(sent: exp.Expression) -> list[set[str]]:
    """What each of the policy's derived tables over ORDERS projects: each derived table reading the table itself and
    projecting no star (the statement's own derived tables read it through a star here)."""
    return [{projection.alias_or_name for projection in select.expressions} for select in sent.find_all(exp.Select)
            if isinstance(select.parent, exp.Subquery) and not select.find(exp.Star)
            and isinstance(select.args.get("from_") and select.args["from_"].this, exp.Table)
            and select.args["from_"].this.name == "ORDERS"]


@pytest.mark.parametrize(("sql", "projected"), [
    ("SELECT ID, SSN FROM ORDERS", {"ID", "SSN"}),
    ("SELECT ID FROM ORDERS WHERE NOTE = 'a'", {"ID", "NOTE"}),
    ("SELECT o.ID FROM ORDERS o JOIN ORDERS p USING (REGION)", {"ID", "REGION"}),
    ("SELECT d.ID FROM (SELECT * FROM ORDERS) d", {"ID", "NOTE", "REGION", "SSN"}),
    ("WITH w AS (SELECT * FROM ORDERS) SELECT d.ID FROM (SELECT W.* FROM W) d", {"ID", "NOTE", "REGION", "SSN"}),
    ("SELECT COUNT(*) AS N FROM ORDERS", {"ID"}),
], ids=["selected", "filtered", "joined-using", "derived-star", "cte-star", "counted"])
@pytest.mark.parametrize("policy", sorted(POLICED_POLICIES))
def test_the_policys_derived_table_projects_what_the_statement_reads_and_never_a_denied_or_computed_column(
        policy, sql, projected):
    """A statement that names its columns has each derived table project those it reads of the table (a star, every
    column it may read), a masked one as NULL; none projects a denied column or one the source computes. One read for
    its rows alone projects one column of its own the policy lets it, unmasked."""
    sent = _sent(_decide(sql, POLICED, POLICED_POLICIES[policy], adapter=_leaked()))
    wrapped = _wrapped_reads(sent)
    # A filter wraps every read of the table; a mask, a read naming the masked column.
    assert bool(wrapped) == ("filtered" in policy or "SSN" in sql), sent.sql("oracle")
    for names in wrapped:
        assert not names & {"SECRET", "LEAKED"}, sent.sql("oracle")
        assert names == projected, sent.sql("oracle")
    if "SSN" in sql and "masked" in policy:
        assert _wrapped_with_null(sent, "ORDERS", "SSN"), sent.sql("oracle")


@pytest.mark.parametrize("column", ["SECRET", "LEAKED"])
def test_a_rewrite_that_projects_a_denied_or_computed_column_is_refused(monkeypatch, column):
    """What is sent is checked again for the deny and for the source's computed columns, after the policy's rewrite."""
    import mnemiq.sql.decide as decide_module

    real = decide_module.apply_row_and_mask

    def projecting(ast, policy, visible, **kwargs):
        rewritten, narrowed = real(ast, policy, visible, **kwargs)
        for select in rewritten.find_all(exp.Select):
            if isinstance(select.args["from_"].this, exp.Table) and select.args["from_"].this.name == "ORDERS":
                select.select(exp.column(column), copy=False)
        return rewritten, narrowed

    monkeypatch.setattr(decide_module, "apply_row_and_mask", projecting)
    for policy in POLICED_POLICIES.values():
        _refused(_decide("SELECT ID, SSN FROM ORDERS", POLICED, policy, adapter=_leaked()),
                 RefusalCode.POLICY_TARGET_UNSUPPORTED)


# --- a call the rendering writes, beside one the statement writes -----------------------------------------------------

DATED = {"ORDERS": {"ID", "NOTE", "AT"}}


@pytest.mark.parametrize("sql", [
    "SELECT ID FROM ORDERS WHERE AT >= TO_DATE('2024-01-01', 'YYYY-MM-DD') AND AT < DATE '2024-02-01'",
    "SELECT ID FROM ORDERS WHERE AT >= TO_TIMESTAMP('2024-01-01 00:00:00', 'YYYY-MM-DD HH24:MI:SS') "
    "AND AT < TIMESTAMP '2024-02-01 00:00:00'",
    "SELECT MOD(ID, 2) AS A, ID % 3 AS B FROM ORDERS",
    "SELECT CEIL(ID) AS A, CEILING(ID) AS B FROM ORDERS",
    "SELECT POWER(ID, 2) AS A, POW(ID, 2) AS B FROM ORDERS",
    "SELECT LENGTH(NOTE) AS A, LEN(NOTE) AS B FROM ORDERS",
    "SELECT LENGTH(NOTE) AS A, char_length(NOTE) AS B FROM ORDERS",
    "SELECT SUBSTR(NOTE, 1, 2) AS A, SUBSTRING(NOTE, 1, 2) AS B FROM ORDERS",
    "SELECT INSTR(NOTE, 'a') AS A, STRPOS(NOTE, 'a') AS B FROM ORDERS",
    "SELECT LOWER(NOTE) AS A, LCASE(NOTE) AS B FROM ORDERS",
    "SELECT LOWER(NOTE) AS A FROM ORDERS WHERE NOTE ILIKE 'a%'",
], ids=["to-date-beside-a-date", "to-timestamp-beside-a-timestamp", "mod-beside-percent", "ceil-beside-ceiling",
        "power-beside-pow", "length-beside-len", "length-beside-char-length", "substr-beside-substring",
        "instr-beside-strpos", "lower-beside-lcase", "lower-beside-ilike"])
def test_a_call_the_rendering_writes_beside_the_same_call_written_is_decided(sql):
    """sqlglot writes these as calls the statement also writes (`DATE '...'` as `TO_DATE(...)`, `ID % 3` as `MOD`):
    each call written is sent as Oracle reads it, and the rendering's own are no rename."""
    assert isinstance(_decide(sql, DATED, AccessPolicy(policy_schema=DATED)), Approved), sql


# --- the mask's owner, by the column Oracle binds a name to --------------------------------------------------------------


@pytest.mark.parametrize("letter", FOLDED_ONTO_ANOTHER, ids=lambda letter: f"U+{ord(letter):04X}")
def test_a_mask_is_reported_on_the_table_whose_column_the_name_binds_to(letter):
    """Masked on U alone, a name Oracle binds to T's column of that name narrows nothing, however it is spelled."""
    stored = _stored_as(letter)
    policy = AccessPolicy(masked={("U", stored)}, policy_schema=FOLDED)
    narrowed = []
    for c in (_spelled(letter), stored):
        verdict = _decide(f"SELECT {c}, (SELECT MAX(ID) FROM U) AS M FROM T", FOLDED, policy)
        assert isinstance(verdict, Approved), verdict
        narrowed.append(verdict.narrowed)
    assert narrowed == [[], []], narrowed


# --- a computed column, by the name Oracle's dictionary stores ---------------------------------------------------------


def test_the_dictionarys_virtual_columns_are_read_by_the_names_it_stores():
    """Direct mode reads each virtual column by its table's and its own name as Oracle stores them."""
    from mnemiq.adapters.oracle import OracleAdapter

    stored = [("VC_T", "LEAKED", '"LEAKFN"("ID")'), ("VC_T", "x\u03a3", '"LEAKFN"("ID")')]

    def rows(sql, **binds):
        assert "virtual_column = 'YES'" in sql, sql
        lower = "lower(table_name)" in sql
        return [((t.lower(), c.lower(), e) if lower else (t, c, e)) for t, c, e in stored]

    adapter = OracleAdapter.__new__(OracleAdapter)
    adapter._schema, adapter._rows = "APP", rows
    assert adapter.virtual_columns() == stored


def test_a_computed_column_is_the_one_its_stored_name_names_and_no_other_spelled_alike():
    """A column created quoted in lower case beside a computed one of the same letters in upper case is another
    column: read, it is decided; the computed one is refused."""
    visible = {"T": {"ID", "XSY", "xsy"}}
    adapter = _computed(("T", "XSY"))
    assert isinstance(_decide('SELECT ID, "xsy" FROM T', visible, AccessPolicy(policy_schema=visible), adapter=adapter),
                      Approved)
    _refused(_decide("SELECT ID, XSY FROM T", visible, AccessPolicy(policy_schema=visible), adapter=adapter),
             RefusalCode.UNRESOLVABLE_CALLS)


def test_the_columns_located_leave_out_a_computed_column_by_its_stored_name_alone():
    from mnemiq.sql.decide import _without_computed

    pairs = [("T", "XSY"), ("T", "xsy"), ("T", "ID")]
    assert _without_computed(pairs, frozenset({("T", "XSY")}), "oracle") == (("T", "xsy"), ("T", "ID"))
    assert _without_computed(pairs, frozenset({("t", "xsy")}), "duckdb") == (("T", "ID"),)


# --- a rewrite never changes what a name of the statement binds to ------------------------------------------------------

# ORDERS has a column MNEMIQ_ROW; ITEMS has a row filter and none of that name.
ROWED = {"ORDERS": {"ID", "MNEMIQ_ROW"}, "ITEMS": {"ID", "QTY"}}
ROWED_FILTERED = AccessPolicy(row_filters={"ITEMS": "ID > 0"}, policy_schema=ROWED)


def _bound_in(sent: exp.Expression, name: str):
    from mnemiq.sql.authz_guard import oracle_bound

    bound = oracle_bound(sent, ROWED)
    return [bound.get(id(column)) for column in sent.find_all(exp.Column) if column.name == name]


@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM ITEMS WHERE MNEMIQ_ROW = 7)",
                                 "SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM ITEMS WHERE MNEMIQ_ROW = 1)",
                                 "SELECT o.ID FROM ORDERS o, ITEMS WHERE MNEMIQ_ROW = 7"],
                         ids=["correlated-true-of-a-row", "correlated-true-of-none", "same-level"])
def test_a_table_read_for_its_rows_alone_is_projected_by_a_column_of_its_own(sql):
    """ITEMS is read for its rows alone, under its row filter: its derived table projects one of ITEMS's own columns,
    so MNEMIQ_ROW still reads ORDERS's column. A name a derived table projects that its table does not have would be
    read by a correlated reference to it, and make a same-level one ambiguous (measured on Oracle Free 23)."""
    sent = _sent(_decide(sql, ROWED, ROWED_FILTERED))
    projected = [{projection.alias_or_name for projection in select.expressions} for select in sent.find_all(exp.Select)
                 if isinstance(select.parent, exp.Subquery) and select.args["from_"].this.name == "ITEMS"]
    assert projected and all(names <= ROWED["ITEMS"] for names in projected), sent.sql("oracle")
    assert {(b.kind, b.table, b.column) for b in _bound_in(sent, "MNEMIQ_ROW")} == {("column", "ORDERS", "MNEMIQ_ROW")}


def test_a_table_whose_every_column_is_withheld_is_projected_by_a_name_the_statement_does_not_use():
    visible = {"ORDERS": {"ID", "MNEMIQ_ROW"}, "ITEMS": {"ID"}}
    policy = AccessPolicy(denied={("ITEMS", "ID")}, row_filters={"ITEMS": "1 = 1"}, policy_schema=visible)
    sent = _sent(_decide("SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM ITEMS WHERE MNEMIQ_ROW = 7)", visible,
                         policy))
    [names] = [{projection.alias_or_name for projection in select.expressions} for select in sent.find_all(exp.Select)
               if isinstance(select.parent, exp.Subquery) and select.args["from_"].this.name == "ITEMS"]
    assert names and not names & {"ID", "MNEMIQ_ROW"}, sent.sql("oracle")
    assert {(b.kind, b.table, b.column) for b in _bound_in(sent, "MNEMIQ_ROW")} == {("column", "ORDERS", "MNEMIQ_ROW")}


def test_a_rewrite_that_changes_what_a_name_of_the_statement_binds_to_is_refused(monkeypatch):
    """What is sent is bound again, and each name the statement wrote must bind as it did in the statement decided."""
    import mnemiq.sql.decide as decide_module

    real = decide_module.apply_row_and_mask

    def capturing(ast, policy, visible, **kwargs):
        rewritten, narrowed = real(ast, policy, visible, **kwargs)
        for select in rewritten.find_all(exp.Select):
            if isinstance(select.parent, exp.Subquery) and select.args["from_"].this.name == "ITEMS":
                select.set("expressions", [exp.alias_(exp.Literal.number(1), "MNEMIQ_ROW")])
        return rewritten, narrowed

    monkeypatch.setattr(decide_module, "apply_row_and_mask", capturing)
    _refused(_decide("SELECT ORDERS.ID FROM ORDERS CROSS JOIN ITEMS WHERE MNEMIQ_ROW = 7", ROWED, ROWED_FILTERED),
             RefusalCode.POLICY_TARGET_UNSUPPORTED)
    # Inside a subquery the name is sent qualified by the source it is read from, which no rewrite's output takes.
    sent = _decide("SELECT ID FROM ORDERS WHERE EXISTS (SELECT 1 FROM ITEMS WHERE MNEMIQ_ROW = 7)", ROWED,
                   ROWED_FILTERED)
    assert isinstance(sent, Approved) and "ORDERS.MNEMIQ_ROW = 7" in sent.target_sql, sent


# --- a call the rendering sends under another name ---------------------------------------------------------------------


def test_a_quoted_call_the_rendering_sends_under_another_name_is_refused():
    """sqlglot writes `"lcase"(NOTE)` for Oracle as `LOWER(NOTE)`: the quoted name names the object as written."""
    for adapter in (_ByName(), _ByName(defined={"lcase"})):
        _refused(_decide('SELECT "lcase"(NOTE) AS A FROM ORDERS', adapter=adapter), RefusalCode.UNPRINTABLE_FOR_TARGET,
                 "lcase")


def test_a_call_the_rendering_sends_under_another_name_is_asked_of_the_source_as_written():
    """`LCASE(NOTE)` is sent as `LOWER(NOTE)`; Oracle would run a function of the schema's named LCASE for the text as
    written, so the name is asked of the source too, and refused where the source defines it."""
    _refused(_decide("SELECT LCASE(NOTE) AS A FROM ORDERS", adapter=_ByName(defined={"lcase"})),
             RefusalCode.UNMODELLED_CALL)
    adapter = _ByName()
    assert isinstance(_decide("SELECT LCASE(NOTE) AS A FROM ORDERS", adapter=adapter), Approved)
    assert "lcase" in adapter.asked[-1]


# --- a USING join's column, unqualified ----------------------------------------------------------------------------------

JOINED = {"ORDERS": {"ID", "REGION"}, "ITEMS": {"ID", "QTY"}, "THIRDS": {"ID", "QTY", "LABEL"}}


@pytest.mark.parametrize("sql", ["SELECT ID, QTY FROM ORDERS JOIN ITEMS USING (ID)",
                                 "SELECT ID FROM ORDERS o JOIN ITEMS i USING (ID) WHERE ID > 1",
                                 "SELECT ID FROM ORDERS JOIN ITEMS USING (ID) JOIN THIRDS USING (ID)"],
                         ids=["unqualified", "in-where", "a-chain-of-using-joins"])
def test_a_using_joins_column_read_unqualified_is_the_joined_column(sql):
    """Measured on Oracle Free 23: unqualified, it is the joined column, which Oracle refuses to qualify (ORA-25154)."""
    assert isinstance(_decide(sql, JOINED, AccessPolicy(policy_schema=JOINED)), Approved), sql


@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS JOIN ITEMS USING (ID) JOIN THIRDS t ON t.LABEL = 'a'",
                                 "SELECT ID, QTY FROM ORDERS JOIN ITEMS USING (ID) JOIN THIRDS USING (QTY)"],
                         ids=["beside-a-source-joined-on", "beside-a-source-joined-by-another-key"])
def test_a_name_of_a_using_join_and_another_source_is_refused_as_ambiguous(sql):
    """Measured on Oracle Free 23: ORA-00918, the name ambiguous."""
    _refused(_decide(sql, JOINED, AccessPolicy(policy_schema=JOINED)), RefusalCode.UNKNOWN_COLUMN)


@pytest.mark.parametrize(("policy", "code"), [
    (AccessPolicy(denied={("ITEMS", "ID")}, policy_schema=JOINED), RefusalCode.UNAUTHORIZED_COLUMN),
    (AccessPolicy(masked={("ORDERS", "ID")}, policy_schema=JOINED), RefusalCode.MASKED_COLUMN_IN_PREDICATE),
], ids=["denied-on-one-side", "masked-on-one-side"])
def test_a_using_joins_column_is_checked_on_both_sides(policy, code):
    _refused(_decide("SELECT ID, QTY FROM ORDERS JOIN ITEMS USING (ID)", JOINED, policy), code)


def test_a_using_joins_column_one_side_does_not_grant_is_refused():
    _refused(_decide("SELECT ID, QTY FROM ORDERS JOIN ITEMS USING (ID)", {**JOINED, "ITEMS": {"QTY"}},
                     AccessPolicy(policy_schema=JOINED)), RefusalCode.UNKNOWN_COLUMN)


def test_a_using_join_under_a_row_filter_is_sent_through_the_policys_derived_tables():
    policy = AccessPolicy(row_filters={"ITEMS": "QTY > 0"}, policy_schema=JOINED)
    sent = _sent(_decide("SELECT ID, QTY FROM ORDERS JOIN ITEMS USING (ID)", JOINED, policy))
    assert sent.find(exp.Subquery) is not None and sent.find(exp.Join).args.get("using"), sent.sql("oracle")


# --- a name binds to the same occurrence of its source through every rewrite -------------------------------------------

SELFED = {"ORDERS": {"ID", "NOTE", "REGION"}, "ITEMS": {"ID", "NOTE"}, "THIRDS": {"ID", "LABEL"}}
SELFED_FILTERED = AccessPolicy(row_filters={"ORDERS": "ID > 0"}, policy_schema=SELFED)


def _rewritten_as(monkeypatch, change):
    """`decide` with the policy's rewrite followed by `change`, applied to each of its derived tables over ORDERS
    (`change(subquery, alias)`)."""
    import mnemiq.sql.decide as decide_module

    real = decide_module.apply_row_and_mask

    def rewriting(ast, policy, visible, **kwargs):
        rewritten, narrowed = real(ast, policy, visible, **kwargs)
        for subquery in list(rewritten.find_all(exp.Subquery)):
            inner = subquery.this
            if isinstance(inner, exp.Select) and isinstance(inner.args["from_"].this, exp.Table) \
                    and inner.args["from_"].this.name == "ORDERS":
                change(subquery, subquery.alias_or_name)
        return rewritten, narrowed

    monkeypatch.setattr(decide_module, "apply_row_and_mask", rewriting)


def test_a_rewrite_that_moves_a_name_to_another_occurrence_of_its_table_is_refused(monkeypatch):
    """The correlated subquery's NOTE reads p's NOTE; a rewrite projecting it from o's derived table alone would make it
    read o's: the same table and column, another occurrence."""
    def change(subquery, alias):
        names = ["ID", "NOTE"] if alias == "o" else ["ID"]
        subquery.this.set("expressions", [exp.column(name) for name in names])

    _rewritten_as(monkeypatch, change)
    _refused(_decide("SELECT ID FROM ORDERS o WHERE EXISTS (SELECT 1 FROM ORDERS p WHERE p.ID = o.ID AND NOTE = 'x')",
                     SELFED, SELFED_FILTERED), RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_a_rewrite_that_swaps_the_aliases_of_two_occurrences_of_a_table_is_refused(monkeypatch):
    swapped = {"a": "b", "b": "a"}

    def change(subquery, alias):
        subquery.this.set("expressions", [exp.column(name) for name in ("ID", "NOTE", "REGION")])
        subquery.set("alias", exp.TableAlias(this=exp.to_identifier(swapped[alias])))

    _rewritten_as(monkeypatch, change)
    _refused(_decide("SELECT a.NOTE, b.REGION FROM ORDERS a JOIN ORDERS b ON a.ID = b.ID", SELFED, SELFED_FILTERED),
             RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_a_name_read_through_a_shadowed_cte_is_held_to_the_cte_its_scope_names():
    """The inner WITH's w is ITEMS's; the outer w, ORDERS's. A name read through the inner one's star is decided as
    ITEMS's column, and sent so."""
    policy = AccessPolicy(row_filters={"ORDERS": "ID > 0", "ITEMS": "ID > 0"}, policy_schema=SELFED)
    for sql in ["WITH w AS (SELECT * FROM ORDERS) SELECT d.NOTE FROM (WITH w AS (SELECT * FROM ITEMS) "
                "SELECT w.* FROM w) d",
                "WITH w AS (SELECT * FROM ITEMS) SELECT d.NOTE FROM (WITH w AS (SELECT * FROM ORDERS) "
                "SELECT w.* FROM w) d"]:
        assert isinstance(_decide(sql, SELFED, policy), Approved), sql


def test_a_cte_reads_the_ctes_defined_before_it():
    sql = "WITH a AS (SELECT * FROM ORDERS), b AS (SELECT * FROM a) SELECT d.ID FROM (SELECT b.* FROM b) d"
    assert isinstance(_decide(sql, SELFED, SELFED_FILTERED), Approved)


def test_a_cte_s_own_name_inside_it_is_decided_as_the_table_s_and_refused_under_a_row_filter():
    """The checks read the table there, and Oracle the CTE: as written it is reported to refuse the statement (ORA-32039,
    a recursive WITH needs a column list; reported, not run here). Under a row filter the CTEs are sent under names of
    their own (`rls._withs_apart`), so Oracle would answer the checks' reading where it took the other."""
    sql = "WITH ORDERS AS (SELECT ID FROM ORDERS) SELECT ID FROM ORDERS"
    assert isinstance(_decide(sql, SELFED, AccessPolicy(policy_schema=SELFED)), Approved)
    _refused(_decide(sql, SELFED, SELFED_FILTERED), RefusalCode.UNMODELLED_SOURCE)


# --- a name two occurrences at one level hold ----------------------------------------------------------------------------


@pytest.mark.parametrize("sql", ["SELECT NOTE FROM ORDERS a, ORDERS b",
                                 "SELECT NOTE FROM (SELECT NOTE FROM ORDERS) a, (SELECT NOTE FROM ITEMS) b"],
                         ids=["two-occurrences-of-a-table", "two-derived-tables"])
def test_a_name_two_sources_of_one_level_hold_alike_is_refused_as_ambiguous(sql):
    """Measured on Oracle Free 23: ORA-00918, whether the two are one table twice or two derived tables."""
    _refused(_decide(sql, SELFED, AccessPolicy(policy_schema=SELFED)), RefusalCode.UNKNOWN_COLUMN)


def test_a_name_qualified_by_one_of_two_occurrences_is_decided():
    assert isinstance(_decide("SELECT a.NOTE FROM ORDERS a, ORDERS b", SELFED, AccessPolicy(policy_schema=SELFED)),
                      Approved)


# --- a USING join's column, in the level that reads it ------------------------------------------------------------------


def test_a_using_join_is_read_in_the_query_its_column_is_named_in():
    """Measured on Oracle Free 23: with a CTE joined ON inside a derived table beside an outer USING join on the name,
    the inner name is ambiguous (ORA-00918); with the CTE joined USING inside the derived table, it is the joined
    column."""
    policy = AccessPolicy(policy_schema=SELFED)
    _refused(_decide("WITH c AS (SELECT ID FROM ORDERS) SELECT x.ID FROM (SELECT ID FROM c JOIN ITEMS ON c.ID = "
                     "ITEMS.ID) x JOIN THIRDS USING (ID)", SELFED, policy), RefusalCode.UNKNOWN_COLUMN)
    assert isinstance(_decide("WITH c AS (SELECT ID FROM ORDERS) SELECT x.ID FROM (SELECT ID FROM c JOIN ITEMS USING "
                              "(ID)) x", SELFED, policy), Approved)


def _after_rewrite(monkeypatch, change):
    """`decide` with the policy's rewrite followed by `change(rewritten)`."""
    import mnemiq.sql.decide as decide_module

    real = decide_module.apply_row_and_mask

    def rewriting(ast, policy, visible, **kwargs):
        rewritten, narrowed = real(ast, policy, visible, **kwargs)
        change(rewritten)
        return rewritten, narrowed

    monkeypatch.setattr(decide_module, "apply_row_and_mask", rewriting)


def test_a_rewrite_that_swaps_the_aliases_of_two_references_to_one_cte_is_refused(monkeypatch):
    """x.ID reads the CTE through x; with the two references' aliases traded it would read it through the other."""
    def change(rewritten):
        x, y = [table for table in rewritten.find_all(exp.Table) if table.name == "MNEMIQ_WITH"]
        x_alias, y_alias = x.args["alias"].copy(), y.args["alias"].copy()
        x.set("alias", y_alias)
        y.set("alias", x_alias)

    _after_rewrite(monkeypatch, change)
    _refused(_decide("WITH w AS (SELECT * FROM ORDERS) SELECT x.ID, y.NOTE FROM w x JOIN w y ON x.ID < y.ID", SELFED,
                     SELFED_FILTERED), RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_a_rewrite_that_reads_an_occurrence_past_the_policys_derived_table_is_refused(monkeypatch):
    """ORDERS's derived table replaced by a plain one over the table, numbered as the occurrence: its names would read
    a table no policy's derived table holds."""
    from mnemiq.sql.authz_guard import OCCURRENCE, POLICYS

    def change(rewritten):
        for subquery in list(rewritten.find_all(exp.Subquery)):
            if POLICYS in subquery.meta:
                plain = exp.Subquery(this=sqlglot.parse_one("SELECT * FROM ORDERS", read="oracle"),
                                     alias=subquery.args["alias"].copy())
                plain.meta[OCCURRENCE] = subquery.meta[OCCURRENCE]
                subquery.replace(plain)

    _after_rewrite(monkeypatch, change)
    _refused(_decide("SELECT ID FROM ORDERS", SELFED, SELFED_FILTERED), RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_a_rewrite_that_trades_the_occurrences_of_two_policy_derived_tables_is_refused(monkeypatch):
    """d.ID reads, through d's star, ORDERS's occurrence inside d; with the two derived tables' numbers traded it would
    read the other occurrence's, e's, which ORDERS is read through for its rows alone."""
    from mnemiq.sql.authz_guard import OCCURRENCE, POLICYS

    def change(rewritten):
        first, second = [subquery for subquery in rewritten.find_all(exp.Subquery) if POLICYS in subquery.meta]
        first.meta[OCCURRENCE], second.meta[OCCURRENCE] = second.meta[OCCURRENCE], first.meta[OCCURRENCE]

    _after_rewrite(monkeypatch, change)
    _refused(_decide("SELECT d.ID FROM (SELECT * FROM ORDERS) d, ORDERS e", SELFED, SELFED_FILTERED),
             RefusalCode.POLICY_TARGET_UNSUPPORTED)


# --- a name read through a qualified star, by the source the star names --------------------------------------------------

STARRED = {"ORDERS": {"ID", "NOTE", "REGION"}, "ITEMS": {"ID", "QTY"}}
_ITEMS_FILTERED = AccessPolicy(row_filters={"ITEMS": "QTY > 0"}, policy_schema=STARRED)


@pytest.mark.parametrize(("sql", "policy"), [
    ("SELECT x.ID FROM (SELECT i.* FROM ORDERS o JOIN ITEMS i ON o.ID = i.ID) x", _ITEMS_FILTERED),
    ("WITH c AS (SELECT i.* FROM ORDERS o JOIN ITEMS i ON o.ID = i.ID) SELECT c.ID FROM c", _ITEMS_FILTERED),
    ("SELECT x.ID, x.QTY FROM (SELECT i.* FROM ORDERS o JOIN ITEMS i ON o.ID = i.ID) x",
     AccessPolicy(masked={("ITEMS", "QTY")}, policy_schema=STARRED)),
    ("SELECT x.ID FROM (SELECT i.* FROM ORDERS o JOIN ITEMS i ON o.ID = i.ID) x",
     AccessPolicy(row_filters={"ORDERS": "ID > 0", "ITEMS": "QTY > 0"}, policy_schema=STARRED)),
    ("SELECT x.NOTE FROM (SELECT b.* FROM ORDERS a JOIN ORDERS b ON a.ID = b.ID) x", SELFED_FILTERED),
], ids=["row-filtered", "through-a-cte", "masked", "both-sides-filtered", "one-of-two-occurrences"])
def test_a_name_read_through_a_qualified_star_is_the_column_of_the_source_the_star_names(sql, policy):
    """`i.*` exposes ITEMS's columns alone: x.ID is ITEMS's ID, held through the policy's derived table over ITEMS, as
    the statement decided reads it."""
    visible = SELFED if "ORDERS a" in sql else STARRED
    assert isinstance(_decide(sql, visible, policy), Approved), sql


def test_a_rewrite_that_requalifies_a_star_to_another_occurrence_of_its_table_is_refused(monkeypatch):
    """x.NOTE reads b's NOTE through `b.*`; requalified as `a.*`, the star would expose a's: the same table and column,
    another occurrence."""
    def change(rewritten):
        for star in rewritten.find_all(exp.Column):
            if isinstance(star.this, exp.Star) and star.table == "b":
                star.set("table", exp.to_identifier("a"))

    _after_rewrite(monkeypatch, change)
    _refused(_decide("SELECT x.NOTE FROM (SELECT b.* FROM ORDERS a JOIN ORDERS b ON a.ID = b.ID) x", SELFED,
                     SELFED_FILTERED), RefusalCode.POLICY_TARGET_UNSUPPORTED)


def test_a_rewrite_that_names_a_projection_before_the_star_a_name_was_read_through_is_refused(monkeypatch):
    """x.ID reads ORDERS's ID through `o.*`; a projection named ID before the star would settle the name first."""
    def change(rewritten):
        for select in rewritten.find_all(exp.Select):
            if any(isinstance(item, exp.Column) and isinstance(item.this, exp.Star) for item in select.expressions):
                select.set("expressions", [exp.alias_(exp.Literal.number(7), "ID"), *select.expressions])

    _after_rewrite(monkeypatch, change)
    policy = AccessPolicy(row_filters={"ORDERS": "ID > 0"}, policy_schema=STARRED)
    _refused(_decide("SELECT x.ID FROM (SELECT o.* FROM ORDERS o JOIN ITEMS i ON o.ID = i.ID) x", STARRED, policy),
             RefusalCode.POLICY_TARGET_UNSUPPORTED)


# --- a NATURAL join's shared column, unqualified -------------------------------------------------------------------------

NATURAL = {"ORDERS": {"ID", "NOTE", "REGION"}, "ITEMS": {"ID", "QTY"}, "THIRDS": {"ID", "LABEL"}}


@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS NATURAL JOIN ITEMS",
                                 "SELECT ID, NOTE, QTY FROM ORDERS NATURAL JOIN ITEMS WHERE ID > 1",
                                 "SELECT ID FROM ORDERS a NATURAL JOIN ORDERS b",
                                 "SELECT ID, NOTE FROM ORDERS a NATURAL JOIN ORDERS b",
                                 "SELECT ID FROM ORDERS NATURAL JOIN ITEMS NATURAL JOIN THIRDS"],
                         ids=["a-shared-column", "beside-each-sides-own", "a-self-join", "a-self-joins-every-column",
                              "a-chain-of-natural-joins"])
def test_a_natural_joins_shared_column_read_unqualified_is_the_joined_column(sql):
    """Measured on Oracle Free 23: unqualified, a column the two sides share is the joined column, which Oracle
    refuses to qualify (ORA-25155)."""
    assert isinstance(_decide(sql, NATURAL, AccessPolicy(policy_schema=NATURAL)), Approved), sql


@pytest.mark.parametrize("sql", ["SELECT ID FROM ORDERS NATURAL JOIN ITEMS JOIN THIRDS t ON t.LABEL = 'a'",
                                 "SELECT LABEL FROM THIRDS a, ORDERS NATURAL JOIN THIRDS b",
                                 "SELECT ID FROM THIRDS a, ORDERS NATURAL JOIN ITEMS"],
                         ids=["beside-a-source-joined-on", "across-a-comma-the-left-side-lacking-it",
                              "across-a-comma-the-left-side-holding-it"])
def test_a_natural_joins_shared_column_beside_another_source_holding_it_is_refused_as_ambiguous(sql):
    """Measured on Oracle Free 23: ORA-00918, the name ambiguous. A NATURAL join's left side is its sources from the
    last comma before it: b's LABEL is joined to nothing, since ORDERS has none, and a's ID is not ORDERS's."""
    _refused(_decide(sql, NATURAL, AccessPolicy(policy_schema=NATURAL)), RefusalCode.UNKNOWN_COLUMN)


@pytest.mark.parametrize(("visible", "policy", "code"), [
    (NATURAL, AccessPolicy(denied={("ITEMS", "ID")}, policy_schema=NATURAL), RefusalCode.UNAUTHORIZED_COLUMN),
    (NATURAL, AccessPolicy(masked={("ORDERS", "ID")}, policy_schema=NATURAL), RefusalCode.UNAUTHORIZED_COLUMN),
    ({**NATURAL, "ITEMS": {"QTY"}}, AccessPolicy(policy_schema=NATURAL), RefusalCode.UNKNOWN_COLUMN),
], ids=["denied-on-one-side", "masked-on-one-side", "not-granted-on-one-side"])
def test_a_natural_joins_shared_column_is_checked_on_both_sides(visible, policy, code):
    _refused(_decide("SELECT ID FROM ORDERS NATURAL JOIN ITEMS", visible, policy), code)


def test_a_natural_join_under_a_row_filter_is_sent_through_the_policys_derived_tables():
    policy = AccessPolicy(row_filters={"ITEMS": "QTY > 0"}, policy_schema=NATURAL)
    sent = _sent(_decide("SELECT ID FROM ORDERS NATURAL JOIN ITEMS", NATURAL, policy))
    assert sent.find(exp.Subquery) is not None, sent.sql("oracle")
    assert (sent.find(exp.Join).args.get("method") or "").upper() == "NATURAL", sent.sql("oracle")


# --- the policy's derived table of a table read for its rows alone, on each engine ---------------------------------------


def test_a_derived_table_with_no_column_to_project_projects_a_constant_on_oracle_alone():
    from mnemiq.sql.rls import ROWS_ONLY, _derived_table

    filt = sqlglot.parse_one("1 = 1")
    oracle = _derived_table(exp.to_table("t"), "t", set(), set(), filt.copy(), engine="oracle").sql(dialect="oracle")
    assert ROWS_ONLY in oracle, oracle
    for engine in ("postgres", "duckdb"):
        rendered = _derived_table(exp.to_table("t"), "t", set(), set(), filt.copy(), engine=engine).sql(dialect=engine)
        assert ROWS_ONLY not in rendered, (engine, rendered)


# --- the words Oracle answers itself -------------------------------------------------------------------------------------


@pytest.mark.parametrize("word", sorted(__import__("mnemiq.sql.authz_guard", fromlist=["ORACLE_ANSWERED"])
                                        .ORACLE_ANSWERED))
def test_a_word_oracle_answers_itself_is_bound_as_its_own_and_still_read_by_every_other_rule(word):
    """No binding refuses it, so a statement that reads no table may use it; where a table is read, it is a bare name
    no granted table lists, and refused as that. ROWNUM and ROWID are refused wherever they stand, by rules of their
    own."""
    own_rule = word in ("ROWNUM", "ROWID")
    no_table = _decide(f"SELECT {word} AS W")
    if own_rule:
        _refused(no_table, RefusalCode.UNKNOWN_COLUMN)
        assert word in no_table.message.split()[0], no_table.message
    else:
        assert isinstance(no_table, Approved), word
    for sql in [f"SELECT {word} AS W FROM ORDERS", f"SELECT ID FROM ORDERS WHERE {word} IS NOT NULL"]:
        _refused(_decide(sql), RefusalCode.UNKNOWN_COLUMN)


# --- an alias, by the name Oracle reads it as --------------------------------------------------------------------------

# LEDGER and ORDERS hold the same names; ORDERS's SECRET is hidden in ALIASED_GRANT, and its NOTE denied or masked.
ALIASED = {"ORDERS": {"ID", "NOTE", "SECRET"}, "LEDGER": {"ID", "NOTE", "SECRET"}}
ALIASED_GRANT = {"ORDERS": {"ID", "NOTE"}, "LEDGER": {"ID", "NOTE", "SECRET"}}
PROTECTED = {
    "hidden": (ALIASED_GRANT, AccessPolicy(policy_schema=ALIASED), "SECRET"),
    "denied": (ALIASED, AccessPolicy(denied={("ORDERS", "NOTE")}, policy_schema=ALIASED), "NOTE"),
    "masked": (ALIASED, AccessPolicy(masked={("ORDERS", "NOTE")}, policy_schema=ALIASED), "NOTE"),
}


def _orders_note_masked(sent: exp.Expression) -> bool:
    """Whether every read of ORDERS in what is sent is the policy's derived table, NOTE projected as NULL."""
    reads = [table for table in sent.find_all(exp.Table) if table.name == "ORDERS"]
    return bool(reads) and all(
        isinstance(table.parent, exp.From) and isinstance(table.parent.parent, exp.Select)
        and any(isinstance(item, exp.Alias) and item.alias == "NOTE" and isinstance(item.this, exp.Null)
                for item in table.parent.parent.expressions)
        for table in reads)


def _protected_read_refused(sql: str, variant: str) -> None:
    visible, policy, column = PROTECTED[variant]
    verdict = _decide(sql.format(c=column), visible, policy)
    if variant == "masked" and isinstance(verdict, Approved):
        assert _orders_note_masked(_sent(verdict)), verdict.target_sql
        return
    _refused(verdict, {"hidden": RefusalCode.UNKNOWN_COLUMN, "denied": RefusalCode.UNAUTHORIZED_COLUMN,
                       "masked": RefusalCode.MASKED_COLUMN_IN_PREDICATE}[variant])


@pytest.mark.parametrize("variant", sorted(PROTECTED))
@pytest.mark.parametrize("sql", [
    'SELECT x.{c} FROM (SELECT O.* FROM LEDGER "o" JOIN ORDERS O ON "o".ID = O.ID) x',
    'WITH c AS (SELECT O.* FROM LEDGER "o" JOIN ORDERS O ON "o".ID = O.ID) SELECT c.{c} FROM c',
    'SELECT x.{c} FROM (SELECT ORD.* FROM LEDGER "Ord" JOIN ORDERS ORD ON "Ord".ID = ORD.ID) x',
    'SELECT x.{c} FROM (SELECT "o".* FROM ORDERS "o" JOIN LEDGER O ON "o".ID = O.ID) x',
    'SELECT x.{c} FROM (SELECT O.* FROM LEDGER "o" JOIN ORDERS O USING (ID)) x',
    'SELECT O.{c} FROM LEDGER "o" JOIN ORDERS O ON "o".ID = O.ID',
    'SELECT "o".{c} FROM ORDERS "o" JOIN LEDGER O ON "o".ID = O.ID',
    'SELECT ID FROM ORDERS O WHERE EXISTS (SELECT 1 FROM LEDGER "o" WHERE "o".ID = O.ID AND O.{c} IS NOT NULL)',
], ids=["unquoted-star-through-a-derived-table", "unquoted-star-through-a-cte", "mixed-case-star", "quoted-star",
        "unquoted-star-beside-a-using-join", "unquoted-qualifier", "quoted-qualifier", "correlated"])
def test_a_name_read_through_an_alias_oracle_tells_apart_only_by_quoting_is_its_own_sources(sql, variant):
    """Measured on Oracle Free 23: `"o"` and `O` are two aliases, and `O.*`, `O.SECRET` or `"o".*` read the table each
    aliases, and no other. Read by the hidden, denied or masked column of ORDERS, the statement is refused, or sent with
    the mask."""
    _protected_read_refused(sql, variant)


@pytest.mark.parametrize("variant", ["none", *sorted(PROTECTED)])
@pytest.mark.parametrize("sql", [
    'SELECT O.{c} FROM LEDGER o JOIN ORDERS "O" ON o.ID = "O".ID',
    'SELECT x.{c} FROM (SELECT O.* FROM LEDGER o JOIN ORDERS "O" ON o.ID = "O".ID) x',
    'SELECT x.{c} FROM (SELECT "o".* FROM ORDERS "o" JOIN LEDGER o ON "o".ID = o.ID) x',
    'SELECT "o".{c} FROM ORDERS "o" JOIN LEDGER o ON "o".ID = o.ID',
], ids=["one-alias-written-twice-qualified", "one-alias-written-twice-star", "two-aliases-spelled-alike-star",
        "two-aliases-spelled-alike-qualified"])
def test_two_sources_one_alias_names_or_spelled_alike_are_refused(sql, variant):
    """`o` and `"O"` are one alias written twice, and Oracle refuses a name read through it (measured: ORA-00918);
    `"o"` and `o`, two aliases spelled alike, which this engine's reading of sources does not tell apart."""
    visible, policy, column = PROTECTED.get(variant, (ALIASED, AccessPolicy(policy_schema=ALIASED), "NOTE"))
    verdict = _decide(sql.format(c=column), visible, policy)
    assert isinstance(verdict, Refusal), verdict


@pytest.mark.parametrize("variant", sorted(PROTECTED))
@pytest.mark.parametrize("sql", [
    'SELECT x.{c} FROM (SELECT "o".* FROM LEDGER "o" JOIN ORDERS O ON "o".ID = O.ID) x',
    'SELECT x.{c} FROM (SELECT O.* FROM ORDERS "o" JOIN LEDGER O ON "o".ID = O.ID) x',
    'WITH c AS (SELECT "Ord".* FROM LEDGER "Ord" JOIN ORDERS ORD ON "Ord".ID = ORD.ID) SELECT c.{c} FROM c',
    'SELECT O.{c} FROM ORDERS "o" JOIN LEDGER O ON "o".ID = O.ID',
    'SELECT x.{c} FROM (SELECT O.* FROM LEDGER O) x',
    'SELECT x.{c} FROM (SELECT b.* FROM ORDERS a JOIN LEDGER b ON a.ID = b.ID) x',
], ids=["quoted-star-of-the-granted-table", "unquoted-star-of-the-granted-table", "mixed-case-star-through-a-cte",
        "unquoted-qualifier-of-the-granted-table", "one-alias", "two-distinct-aliases"])
def test_a_name_read_through_an_alias_of_the_table_it_may_read_is_decided(sql, variant):
    """The controls: each reads LEDGER's column, granted, undenied and unmasked."""
    visible, policy, column = PROTECTED[variant]
    assert isinstance(_decide(sql.format(c=column), visible, policy), Approved), (sql, variant)


@pytest.mark.parametrize(("sql", "approved"), [
    ('SELECT "o".* FROM ORDERS "o" JOIN (SELECT 1 AS X FROM DUAL) o ON 1 = 1', False),
    ('SELECT O.* FROM (SELECT ID FROM LEDGER) "o" JOIN ORDERS O ON 1 = 1', False),
    ('SELECT "o".* FROM (SELECT ID FROM LEDGER) "o" JOIN ORDERS O ON 1 = 1', True),
    ('SELECT O.* FROM ORDERS "o" JOIN (SELECT ID FROM LEDGER) O ON 1 = 1', True),
], ids=["quoted-over-the-table-beside-one-written-alike", "unquoted-over-the-table", "quoted-over-a-derived-table",
        "unquoted-over-a-derived-table"])
def test_a_qualified_star_is_read_over_the_source_its_qualifier_names(sql, approved):
    """A star over a base table is refused, one over a derived table's named columns read through: the source the
    qualifier names, by Oracle's identity of each alias."""
    verdict = _decide(sql, ALIASED_GRANT, AccessPolicy(policy_schema=ALIASED))
    if approved:
        assert isinstance(verdict, Approved), verdict
    else:
        _refused(verdict, RefusalCode.SELECT_STAR)


@pytest.mark.parametrize(("sql", "kind"), [
    ('SELECT "o".NOTE FROM ORDERS "o" JOIN LEDGER o ON 1 = 1', "alike"),
    ('SELECT NOTE FROM ORDERS "o" JOIN LEDGER o ON 1 = 1', "alike"),
    ('SELECT O.NOTE FROM LEDGER o JOIN ORDERS "O" ON 1 = 1', "ambiguous"),
    ('SELECT x.NOTE FROM (SELECT O.* FROM LEDGER o JOIN ORDERS "O" ON 1 = 1) x', "ambiguous"),
], ids=["spelled-alike-qualified", "spelled-alike-bare", "one-alias-twice-qualified", "one-alias-twice-star"])
def test_the_binder_reads_no_source_two_sources_go_by(sql, kind):
    from mnemiq.sql.authz_guard import oracle_bound

    ast = sqlglot.parse_one(sql, read="oracle")
    bound = oracle_bound(ast, ALIASED)
    [note] = [column for column in ast.find_all(exp.Column) if column.name == "NOTE" and column.parent_select is ast]
    assert bound[id(note)].kind == kind, bound[id(note)]


# --- one reading of a FROM item's name, for the binder, the shape check and Oracle's binding ----------------------------

GROUPED = {"LEDGER": {"ID", "NOTE"}, "ORDERS": {"ID", "SECRET"}}


@pytest.mark.parametrize("policy", [AccessPolicy(policy_schema=GROUPED),
                                    AccessPolicy(masked={("LEDGER", "NOTE")}, policy_schema=GROUPED),
                                    AccessPolicy(row_filters={"LEDGER": "ID > 0"}, policy_schema=GROUPED)],
                         ids=["plain", "masked", "row-filtered"])
def test_a_derived_table_first_in_a_parenthesised_join_is_read_by_its_own_name(policy):
    """The derived table is read by its alias, never by the join's parentheses around it, so a star qualified by the
    alias reads it, and the column under it is masked or filtered where the policy says."""
    verdict = _decide("SELECT x.NOTE FROM (SELECT O.* FROM ((SELECT L.* FROM LEDGER L) O JOIN ORDERS R ON O.ID = R.ID)) x",
                      GROUPED, policy)
    sent = _sent(verdict)
    if policy.masked:
        assert "NULL AS NOTE" in sent.sql(dialect="oracle"), verdict.target_sql
    if policy.row_filters:
        assert "ID > 0" in verdict.target_sql, verdict.target_sql


def test_a_star_qualified_by_a_derived_table_first_in_a_parenthesised_join_reads_no_other_item():
    verdict = _decide("SELECT x.SECRET FROM (SELECT O.* FROM ((SELECT ID FROM LEDGER) O JOIN ORDERS R ON O.ID = R.ID)) x",
                      GROUPED, AccessPolicy(policy_schema=GROUPED))
    _refused(verdict, RefusalCode.UNKNOWN_COLUMN)


def test_a_pivoted_item_is_read_by_its_pivot_alias_by_the_binder_and_the_shape_check_alike():
    from sqlglot.optimizer.scope import build_scope

    from mnemiq.sql.guard import _entry_name
    from mnemiq.sql.identifiers import entry_name
    from mnemiq.sql.scope import _source_name

    tree = sqlglot.parse_one("SELECT p.W FROM ORDERS PIVOT (COUNT(ID) FOR REGION IN ('w' AS W)) p", read="oracle")
    item = tree.find(exp.Table)
    scope = next(iter(build_scope(tree).traverse()))
    assert entry_name(item, "oracle") == _entry_name(item, "oracle") == _source_name(scope, "ORDERS", "oracle") == "P"


def test_a_source_whose_own_scopes_cannot_be_read_is_not_taken_for_two_sources_written_alike(monkeypatch):
    from sqlglot.errors import OptimizeError

    from mnemiq.sql import scope as scope_module

    def unreadable(*args, **kwargs):
        raise OptimizeError("Cannot build a scope for set operation operand")

    monkeypatch.setattr(scope_module, "_exposed", unreadable)
    tree = sqlglot.parse_one("SELECT d.ID FROM (SELECT ID FROM ORDERS) d", read="oracle")
    bound = scope_module.oracle_bindings(tree, SCHEMA, frozenset())
    assert [binding.kind for node_id, binding in bound.items() if binding.kind != "column"] == ["unreadable"]

    def alike(*args, **kwargs):
        raise OptimizeError("Alias already used: o")

    monkeypatch.setattr(scope_module, "_exposed", alike)
    bound = scope_module.oracle_bindings(tree, SCHEMA, frozenset())
    assert [binding.kind for node_id, binding in bound.items() if binding.kind != "column"] == ["alike"]


def test_a_qualifier_two_sources_go_by_is_named_as_written_in_the_refusal():
    from mnemiq.sql.authz_guard import _binding_refusal
    from mnemiq.sql.scope import OracleBinding

    column = sqlglot.parse_one('SELECT "Ab".ID FROM ORDERS', read="oracle").find(exp.Column)
    refused = _binding_refusal(column, OracleBinding("ambiguous"), GRANT, "oracle")
    assert '"Ab"' in refused.message and '`o`' not in refused.message, refused.message


def test_an_on_after_an_apply_is_held_to_the_statement_as_written():
    """sqlglot writes an APPLY for Oracle as a JOIN LATERAL that ends no join, and the statement as received binds the
    ON past it; the statement as written is held to the shared binding too, which reads an APPLY as a comma."""
    _refused(_decide("SELECT b.ID FROM ORDERS a CROSS APPLY (SELECT 1 AS Y FROM ITEMS) l JOIN ORDERS b ON a.REGION = b.REGION"),
             RefusalCode.UNKNOWN_COLUMN, "a.REGION")


def test_a_statement_read_in_another_dialect_is_rendered_for_oracle_with_its_types_as_that_dialect_writes_them():
    """Read as BigQuery, FLOAT is 64-bit, and Oracle is sent the type BigQuery means, as every other engine is sent a
    statement read in another dialect."""
    verdict = _decide("SELECT CAST(ID AS FLOAT) AS F FROM ORDERS", dialect="bigquery")
    assert "DOUBLE PRECISION" in _sent(verdict).sql(dialect="oracle"), verdict.target_sql


# --- both readings of a name asked by the policy checks -----------------------------------------------------------------

BOTH_READINGS = "SELECT (SELECT MAX(QTY) FROM ITEMS WHERE REGION = 'w') AS M FROM ORDERS"
BOTH_GRANT = {"ORDERS": {"ID", "REGION"}, "ITEMS": {"ID", "QTY"}}


@pytest.mark.parametrize("denied", [("ORDERS", "REGION"), ("ITEMS", "REGION")])
def test_the_deny_is_asked_about_the_column_oracle_binds_and_every_table_the_shared_binding_may_read(denied):
    """Listed from the grant alone, ITEMS may hide REGION: the shared binding binds the name to no table and asks every
    table it may read, while Oracle binds it to ORDERS.REGION. Either reading's denied column refuses it."""
    from mnemiq.sql.cls import check_cls

    verdict = check_cls(sqlglot.parse_one(BOTH_READINGS, read="oracle"), AccessPolicy(denied={denied}), "oracle",
                        BOTH_GRANT)
    _refused(verdict, RefusalCode.UNAUTHORIZED_COLUMN, "REGION")


@pytest.mark.parametrize("computed", [("ORDERS", "REGION"), ("ITEMS", "REGION")])
def test_a_computed_column_is_asked_about_by_either_reading_of_the_name(computed):
    """The same two readings as the deny's: a column the source computes on read refuses the name whichever reading
    reads it."""
    from mnemiq.sql.authz_guard import check_opaque_columns

    verdict = check_opaque_columns(sqlglot.parse_one(BOTH_READINGS, read="oracle"), frozenset({computed}), "oracle",
                                   BOTH_GRANT)
    _refused(verdict, RefusalCode.UNRESOLVABLE_CALLS, "REGION")


def test_the_mask_rewrite_masks_the_table_oracle_binds_where_the_shared_binding_names_another(monkeypatch):
    """Where the shared binding binds a name to one table and Oracle binds it to another, each table whose masked column
    either reading reads is masked."""
    from mnemiq.sql import rls

    real = rls.column_tables

    def elsewhere(ast, *args, bound_here=None, **kwargs):
        found = real(ast, *args, bound_here=bound_here, **kwargs)
        for column in ast.find_all(exp.Column):
            if column.name == "REGION":
                found[id(column)] = "ITEMS"  # the shared binding's reading, here another table than Oracle's
                if bound_here is not None:
                    bound_here.add(id(column))
        return found

    monkeypatch.setattr(rls, "column_tables", elsewhere)
    masked, _ = rls.apply_row_and_mask(sqlglot.parse_one(BOTH_READINGS, read="oracle"),
                                       AccessPolicy(masked={("ORDERS", "REGION")}), BOTH_GRANT, dialect="oracle",
                                       executes_as="oracle")
    assert "NULL AS REGION FROM ORDERS" in masked.sql(dialect="oracle"), masked.sql(dialect="oracle")


# --- the statement as rendered is the text that is sent ------------------------------------------------------------------

@pytest.mark.parametrize("policy", [AccessPolicy(policy_schema=WEEKS), MASKED_WEEK], ids=["none", "masked"])
def test_the_statement_as_rendered_is_held_to_read_back_node_for_node_before_it_is_decided_again(monkeypatch, policy):
    """On Oracle the statement decided again as rendered is Oracle's printer's text of the statement decided, held to
    read back as that statement node for node before it is decided: the text decided again is the text that runs."""
    import mnemiq.sql.decide as decide_module

    calls = []
    real_sent, real_shape = decide_module._sent_as_decided, decide_module.check_shape

    def sent(tree, columns, *, policys):
        text = real_sent(tree, columns, policys=policys)
        calls.append(("sent", text))
        return text

    def shape(sql, **kwargs):
        calls.append(("shape", sql))
        return real_shape(sql, **kwargs)

    monkeypatch.setattr(decide_module, "_sent_as_decided", sent)
    monkeypatch.setattr(decide_module, "check_shape", shape)
    verdict = _decide("SELECT ID, WEEK FROM ORDERS WHERE ID > 1", WEEKS, policy)
    assert isinstance(verdict, Approved), verdict
    # the statement as written, then its rendering (held node for node first), then that same text decided again
    assert [kind for kind, _ in calls[:3]] == ["shape", "sent", "shape"], calls
    assert calls[2][1] == calls[1][1] and "FETCH" not in calls[1][1], calls
    if policy is MASKED_WEEK:
        return
    assert verdict.target_sql.startswith(calls[1][1]), (verdict.target_sql, calls[1][1])


def test_a_rendering_that_does_not_read_back_node_for_node_is_never_decided_again(monkeypatch):
    import mnemiq.sql.decide as decide_module

    decided_again = []
    monkeypatch.setattr(decide_module, "same_tree", lambda back, tree: False)
    real_checked = decide_module._checked
    monkeypatch.setattr(decide_module, "_checked", lambda *a, **k: decided_again.append(k.get("rendered", False))
                        or real_checked(*a, **k))
    verdict = _decide("SELECT ID FROM ORDERS", WEEKS, AccessPolicy(policy_schema=WEEKS))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, verdict
    # decided as written, then refused at its rendering, which is never decided again
    assert decided_again == [False], decided_again


# --- a write's own table, named as a qualifier --------------------------------------------------------------------------

WRITTEN = {"SINK": {"ID", "NOTE", "REF"}, "ORDERS": {"ID", "NOTE"}}


def _write(sql, policy=None):
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.decide_write import decide_write

    visible = {table: set(columns) for table, columns in WRITTEN.items()}
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset({"SINK"})),
                        policy=policy or AccessPolicy(policy_schema=WRITTEN), dialect="oracle", target="oracle",
                        writes_enabled=True)


@pytest.mark.parametrize(("sql", "spelled", "unqualified"), [
    ("UPDATE SINK SET NOTE='x' WHERE SINK.ID=1", "SINK.ID", "UPDATE SINK SET NOTE='x' WHERE ID=1"),
    ("UPDATE SINK T SET T.NOTE='x' WHERE T.ID=1", "T.NOTE", "UPDATE SINK T SET NOTE='x' WHERE ID=1"),
    ("DELETE FROM SINK S WHERE S.ID=1", "S.ID", "DELETE FROM SINK S WHERE ID=1"),
    ("UPDATE SINK SET NOTE=(SELECT O.NOTE FROM ORDERS O WHERE O.ID=SINK.REF) WHERE ID=1", "SINK.REF",
     "UPDATE SINK SET NOTE=(SELECT O.NOTE FROM ORDERS O WHERE O.ID=REF) WHERE ID=1"),
], ids=["update-by-name", "update-by-alias", "delete-by-alias", "a-subquery-by-name"])
def test_a_column_qualified_with_the_written_table_is_refused_on_oracle_and_written_unqualified_is_not(
        sql, spelled, unqualified):
    """On Oracle a column qualified with the table an UPDATE or a DELETE writes is refused in the write's own SET or
    WHERE, saying so and how to write it; the same write naming the column unqualified is approved, the name read as
    the written table's column. Inside a subquery the qualifier names the written table, and is approved as written."""
    if "REF" in unqualified:
        approved = _write(sql)
        assert not isinstance(approved, Refusal) and spelled in approved.target_sql, approved
        # Written bare, it is sent qualified by the written table's name, and held to its policy.
        approved = _write(unqualified)
        assert not isinstance(approved, Refusal) and spelled in approved.target_sql, approved
        denied = _write(unqualified, AccessPolicy(denied={("SINK", "REF")}, policy_schema=WRITTEN))
        assert isinstance(denied, Refusal) and denied.code is RefusalCode.UNAUTHORIZED_COLUMN, denied
        return
    refused = _write(sql)
    assert isinstance(refused, Refusal) and refused.code is RefusalCode.UNKNOWN_COLUMN, refused
    assert refused.subject == spelled and "the table this statement writes" in refused.message, refused
    assert "derived table" not in refused.message and "without a qualifier" in refused.message, refused
    assert "limit of this deployment" in refused.message, refused  # mnemiq's limit, not Oracle's
    assert not isinstance(_write(unqualified), Refusal), unqualified


def test_the_same_qualifier_of_a_table_a_write_does_not_write_keeps_its_own_refusal():
    refused = _write("INSERT INTO SINK (ID, NOTE) SELECT SINK.ID, O.NOTE FROM ORDERS O")
    assert isinstance(refused, Refusal) and "the table this statement writes" not in refused.message, refused

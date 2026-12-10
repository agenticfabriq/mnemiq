"""On Oracle, a statement's calls are read from the statement as Oracle receives it: rendered for Oracle, and read back by
Oracle's own tokenizer and parser. Each call is read by the names the rendering hands Oracle, so a literal never
contributes one. That covers a call the renderer composes inside one node (`LOWER_HEX(x)` is sent as `LOWER(HEX(x))`),
a node that renders as a call without being a function node (`SCOPE_RESOLUTION(x)`), and a node that renders as a bare
word (`SESSION_USER()` is sent as `SESSION_USER`, `WEEK_START(x)` as `WEEK`). Oracle runs the schema's own function of
each name it is sent: measured on Oracle Free 23, `LOWER(HEX(x))` ran the schema's `HEX`, and `SESSION_USER`,
`CURRENT_CATALOG`, `LOCALTIME` and `WEEK` each ran the schema's function of that name.

On an Oracle target, a qualified call the source did not place is refused, with or without an adapter.

PostgreSQL and DuckDB read a statement, a stored expression and a view body as before: each name written before an
open parenthesis in the text, and a view body in its own dialect.
"""

from __future__ import annotations

import logging
import re

import pytest
from sqlglot import exp, parse_one

from mnemiq.contract.semantic import ViewDefinition
from mnemiq.sql.authz_guard import check_unmodelled_calls
from mnemiq.sql.decide import decide
from mnemiq.sql.functions import (
    FunctionInventory,
    UnreadableCalls,
    called_names,
    inventory_from,
    names_called_in,
    split_qualified,
)
from mnemiq.sql.verdict import Refusal, RefusalCode
from tests.test_function_inventory_by_name import _ByName

VISIBLE = {"ORDERS": {"ID", "REGION", "NOTE"}}


def _called(sql: str) -> frozenset[str]:
    return called_names(parse_one(sql, read="oracle"), "oracle", "oracle")


def _decide(sql, adapter):
    return decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")


# --- a call the rendering composes, or a node that renders as one ----------------------------------------------------


@pytest.mark.parametrize(("sql", "names"), [
    ("SELECT LOWER_HEX(NOTE) AS H FROM ORDERS", {"lower", "hex"}),
    ("SELECT TO_ARRAY(NOTE) AS A FROM ORDERS", {"array"}),
    ("SELECT EXPLODING_GENERATE_SERIES(1, 3) AS N FROM ORDERS", {"unnest", "generate_series"}),
    ("SELECT SCOPE_RESOLUTION(NOTE) AS S FROM ORDERS", {"scope_resolution"}),
    ("SELECT UNICODE(NOTE) AS U FROM ORDERS", {"ascii", "unistr"}),
], ids=["lower-hex", "to-array", "exploding-generate-series", "scope-resolution", "unicode"])
def test_a_call_the_rendering_composes_is_read_by_every_name_it_sends(sql, names):
    assert names <= _called(sql)


@pytest.mark.parametrize(("sql", "subject"), [
    ("SELECT LOWER_HEX(NOTE) AS H FROM ORDERS", "hex"),
    ("SELECT TO_ARRAY(NOTE) AS A FROM ORDERS", "array"),
    ("SELECT EXPLODING_GENERATE_SERIES(1, 3) AS N FROM ORDERS", "generate_series"),
    ("SELECT SCOPE_RESOLUTION(NOTE) AS S FROM ORDERS", "scope_resolution"),
], ids=["lower-hex", "to-array", "exploding-generate-series", "scope-resolution"])
def test_a_call_the_rendering_composes_is_refused_where_the_schema_defines_it(sql, subject):
    """The call is refused as the schema's own function where the statement written names no such call."""
    verdict = _decide(sql, _ByName(defined={subject}))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
    assert verdict.subject == subject and "defined by this source itself" in verdict.message


@pytest.mark.parametrize(("sql", "word"), [
    ("SELECT SESSION_USER() AS R FROM ORDERS", "session_user"),
    ("SELECT CURRENT_CATALOG() AS R FROM ORDERS", "current_catalog"),
    ("SELECT LOCALTIME() AS R FROM ORDERS", "localtime"),
    ("SELECT WEEK_START(ID) AS R FROM ORDERS", "week"),
], ids=["session-user", "current-catalog", "localtime", "week-start"])
def test_a_call_that_renders_as_a_bare_word_is_read_by_that_word(sql, word):
    assert word in _called(sql)


def test_a_call_that_renders_as_a_bare_word_is_refused_where_the_schema_defines_it():
    """Refused before the call is decided: sqlglot writes `WEEK_START(ID)` for Oracle as `WEEK`, saying it cannot write
    the call, and the statement is refused as one that cannot be written for Oracle as it reads."""
    verdict = _decide("SELECT WEEK_START(ID) AS R FROM ORDERS", _ByName(defined={"week"}))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, verdict


# Every name a rendering writes before an open parenthesis, the text of its literals left out: the names Oracle reads a
# call by. sqlglot writes a literal's quote doubled, so a quote inside one cannot end it here.
_LITERAL = re.compile(r"'(?:[^']|'')*'")
_HEAD = re.compile(r'("[^"]+"|[^\W\d][\w$#]*)\s*\(')
_WORD = re.compile(r"^[^\W\d][\w$#]*$")


def _every_expression_class() -> list[type]:
    found, todo = set(), [exp.Expression]
    while todo:
        for cls in todo.pop().__subclasses__():
            if cls not in found:
                found.add(cls)
                todo.append(cls)
    return sorted(found, key=lambda cls: cls.__name__)


def _one_of(cls: type) -> exp.Expression:
    """An instance of `cls` with a column for each argument it requires (a list of one where it takes a list)."""
    arguments = {}
    for index, (name, required) in enumerate(cls.arg_types.items()):
        if required:
            column = exp.column(f"C{index}")
            arguments[name] = [column] if name == "expressions" else column
    return cls(**arguments)


def test_every_name_each_expression_class_renders_a_call_by_on_oracle_is_read():
    """The sweep: every sqlglot expression class, function or not, as one call in a statement rendered for Oracle.
    Every name its rendering calls, and the word of a function that renders as a bare word, is among the names read,
    or the statement's calls are refused as unreadable. A class that does not render as part of a statement is left
    out."""
    logging.disable(logging.WARNING)  # sqlglot warns of each function Oracle lacks; the rendering is what is read
    try:
        missed, read, unreadable = [], 0, 0
        for cls in _every_expression_class():
            try:
                node = _one_of(cls)
                statement = exp.select(exp.alias_(node, "X")).from_("T")
                text = statement.sql(dialect="oracle")
                alone = node.sql(dialect="oracle")
            except Exception:
                continue  # no statement of it renders
            expected = {name.strip('"').lower() for name in _HEAD.findall(_LITERAL.sub("''", text))}
            if isinstance(node, exp.Func) and _WORD.match(alone.strip()):
                expected.add(alone.strip().lower())
            try:
                got = called_names(statement, "oracle")
            except UnreadableCalls:
                unreadable += 1
                continue
            read += 1
            if not expected <= got:
                missed.append((cls.__name__, text, sorted(expected - got)))
    finally:
        logging.disable(logging.NOTSET)
    assert read > 500, read
    assert missed == [], missed


def test_text_in_a_literal_never_counts_and_a_qualified_call_is_read_by_every_part_it_is_sent_with():
    called = _called("SELECT LOWER(HEX(NOTE)), 'OTHER.UPPER(x)', SYS.DBMS_LOB.SUBSTR(NOTE, 1, 1), "
                     "DBMS_RANDOM.VALUE() FROM ORDERS WHERE NOTE <> 'q(r' AND REGION = 'Mr. Smith (VIP)'")
    assert {name for name in called if split_qualified(name)} == {"sys.dbms_lob.substr", "dbms_random.value"}
    assert not {"smith", "q", "other.upper"} & called


@pytest.mark.parametrize("sql", [
    "SELECT OTHER.UPPER(REGION) AS R FROM ORDERS", 'SELECT "Other"."Upper"(NOTE) AS R FROM ORDERS',
    "SELECT SYS.DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS", "SELECT DBMS_RANDOM.VALUE AS V FROM ORDERS",
    "SELECT OTHER.PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY ID) AS P FROM ORDERS",
])
def test_the_parts_a_qualified_call_is_asked_by_are_the_parts_the_rendering_sends(sql):
    """Asked of the source exactly as Oracle is handed it: every part, none dropped or added."""
    rendered = parse_one(sql, read="oracle").sql(dialect="oracle")
    sent = {tuple(part.strip('"') if part.startswith('"') else part.upper() for part in re.findall(
        r'"[^"]+"|[^\W\d][\w$#]*', head)) for head in re.findall(
        r'((?:(?:"[^"]+"|[^\W\d][\w$#]*)\s*\.\s*)+(?:"[^"]+"|[^\W\d][\w$#]*))\s*\(', _LITERAL.sub("''", rendered))}
    asked = {split_qualified(name) for name in _called(sql) if split_qualified(name)}
    assert asked == sent and sent


def test_a_statement_whose_rendering_for_oracle_cannot_be_read_back_is_refused_as_unreadable():
    """`APPLY(...)` renders after a column with no operator between, which Oracle's parser does not read back: the
    statement's calls and names cannot be read as Oracle would receive them."""
    from mnemiq.sql.authz_guard import check_access

    statement = exp.select(exp.alias_(exp.Apply(this=exp.column("ID"), expression=exp.column("NOTE")), "X")).from_(
        "ORDERS")
    with pytest.raises(UnreadableCalls):
        called_names(statement, "oracle")
    refused = check_access(statement, VISIBLE, "oracle")
    assert refused is not None and refused.code is RefusalCode.UNRESOLVABLE_CALLS, refused


# --- what the rendering reads, authorized as Oracle receives it -------------------------------------------------------


@pytest.mark.parametrize("visible", [{"ORDERS": {"ID"}}, {"ORDERS": {"ID", "WEEK"}}], ids=["week-not-granted",
                                                                                          "week-granted"])
def test_a_rendering_that_reads_a_name_the_statement_does_not_is_refused(visible):
    """`WEEK_START(ID)` would be sent as `WEEK`, which Oracle reads as a column of ORDERS where it has one, or as a
    function: refused whether or not the grant lists it, as a statement sqlglot cannot write for Oracle as it reads
    (and, written the other way, as a name the statement as written never reads: `reads_only_what_it_names`)."""
    from mnemiq.sql.authz_guard import reads_only_what_it_names

    verdict = decide("SELECT WEEK_START(ID) AS X FROM ORDERS", visible, adapter=_ByName(), dialect="oracle",
                     target="oracle")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, verdict
    refused = reads_only_what_it_names(parse_one("SELECT WEEK AS X FROM ORDERS", read="oracle"),
                                       parse_one("SELECT WEEK_START(ID) AS X FROM ORDERS", read="oracle"), visible)
    assert refused is not None and refused.code is RefusalCode.UNKNOWN_COLUMN and refused.subject == "WEEK", refused


@pytest.mark.parametrize("sql", ["SELECT DATEDIFF(ID, ID, LEAKFN) AS D FROM ORDERS",
                                 "SELECT TS_OR_DS_ADD(NOTE, 1, LEAKFN) AS D FROM ORDERS",
                                 "SELECT TRUNC(NOTE, LEAKFN) AS D FROM ORDERS"])
def test_a_word_in_a_unit_argument_oracle_evaluates_is_refused_unless_a_column_has_it(sql):
    """Oracle evaluates such an argument (measured: `TRUNC(CREATED, LEAKFN)` ran the schema's `LEAKFN`)."""
    for adapter in (_ByName(), None):
        verdict = decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)
        assert verdict.subject == "LEAKFN", (sql, verdict)


def test_a_word_as_a_date_truncation_s_unit_is_refused_before_it_is_sent():
    """A TIMESTAMP_TRUNC reaches Oracle as its TRUNC by the format of a unit it names, never with the word itself
    (`date_trunc`): a word that is no unit is refused, naming it, before anything is sent."""
    for adapter in (_ByName(), None):
        verdict = decide("SELECT TIMESTAMP_TRUNC(NOTE, LEAKFN) AS D FROM ORDERS", VISIBLE, adapter=adapter,
                         dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNPRINTABLE_FOR_TARGET, verdict
        assert verdict.subject == "LEAKFN", verdict


def test_a_unit_is_a_name_only_where_the_rendering_writes_it_bare():
    """sqlglot reads `DATE_ADD(x, 1, 'DAY')` back with its unit a word, which Oracle is sent as the literal written."""
    from mnemiq.sql.scope import bare_names

    tree = parse_one("SELECT DATE_ADD(NOTE, 1, 'DAY') AS A, TIMESTAMP_TRUNC(NOTE, LEAKFN) AS B FROM ORDERS",
                     read="oracle")
    assert [node.name for node in bare_names(tree) if isinstance(node, exp.Var)] == ["LEAKFN"]


def test_the_binder_reads_a_bare_word_as_a_keyword_where_the_word_rule_does():
    """One reading of where a bare word is a keyword: the binder binds every bare word that rule does not read as a
    keyword (`reading.var_is_a_keyword`), a time zone written bare included, and none it does."""
    from mnemiq.sql.reading import var_is_a_keyword
    from mnemiq.sql.scope import bare_names

    zoned = exp.select(exp.AtTimeZone(this=exp.column("NOTE"), zone=exp.var("LEAKFN")).as_("Z")).from_("ORDERS")
    assert [node.name for node in bare_names(zoned) if isinstance(node, exp.Var)] == ["LEAKFN"]
    tree = parse_one("SELECT EXTRACT(DAY FROM NOTE) AS D, NOTE + INTERVAL '1' DAY AS E, DATEDIFF(ID, ID, LEAKFN) AS F "
                     "FROM ORDERS", read="oracle")
    bound = {id(node) for node in bare_names(tree) if isinstance(node, exp.Var)}
    words = list(tree.find_all(exp.Var))
    assert len(words) == 3 and {id(w) for w in words if not var_is_a_keyword(w, "oracle")} == bound, \
        [(w.name, w.arg_key) for w in words]


@pytest.mark.parametrize("sql", ["SELECT EXTRACT(DAY FROM NOTE) AS D FROM ORDERS",
                                 "SELECT TRUNC(NOTE, 'MM') AS D FROM ORDERS",
                                 "SELECT NOTE + INTERVAL '1' DAY AS D FROM ORDERS",
                                 "SELECT CAST(NOTE AS VARCHAR2(10)) AS C, CAST(NOTE AS CLOB) AS L FROM ORDERS",
                                 "SELECT CAST(NOTE AS XMLTYPE) AS X FROM ORDERS",
                                 "SELECT JSON_VALUE(NOTE, '$.v' RETURNING VARCHAR2(10)) AS V FROM ORDERS"])
def test_a_keyword_and_a_built_in_type_are_decided_as_before(sql):
    assert not isinstance(_decide(sql, _ByName()), Refusal), sql


@pytest.mark.parametrize("sql", ["SELECT CAST(NOTE AS OTHER.T) AS C FROM ORDERS",
                                 "SELECT JSON_VALUE(NOTE, '$' RETURNING OTHER.T) AS V FROM ORDERS",
                                 "SELECT CAST(NOTE AS SYS.T) AS C FROM ORDERS"])
def test_a_type_named_with_a_schema_is_refused(sql):
    """No source here places a schema's type. Measured on Oracle Free 23: a CAST to, and a JSON_VALUE returning,
    another schema's object type ran none of its code; refused all the same, since nothing says what it is."""
    for adapter in (_ByName(), None):
        verdict = decide(sql, VISIBLE, adapter=adapter, dialect="oracle", target="oracle")
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, (sql, verdict)
        assert "type" in verdict.message, verdict


def test_a_table_the_statement_as_received_reads_and_the_statement_as_decided_does_not_is_refused():
    from mnemiq.sql.authz_guard import reads_only_what_it_names

    refused = reads_only_what_it_names(parse_one("SELECT ORDERS.ID FROM ORDERS, ITEMS", read="oracle"),
                                       parse_one("SELECT ORDERS.ID FROM ORDERS", read="oracle"), VISIBLE)
    assert refused is not None and refused.code is RefusalCode.UNKNOWN_TABLE and refused.subject == "ITEMS", refused
    assert reads_only_what_it_names(parse_one("SELECT ID FROM ORDERS", read="oracle"),
                                    parse_one("SELECT ID FROM ORDERS WHERE NOTE = 'x'", read="oracle"), VISIBLE) is None


def test_a_literal_is_told_from_a_word_by_its_token_type_exactly():
    """A keyword whose name ends like a literal's (`LINESTRING`, `FIXEDSTRING`) is a word a call can be named by."""
    from mnemiq.sql.functions import _calls_spelled

    assert {"linestring", "fixedstring"} <= _calls_spelled("SELECT LINESTRING(x), FIXEDSTRING(y) FROM t", "clickhouse")
    assert _calls_spelled("SELECT 'a(b', N'c(d', 1 FROM t", "oracle") == set()


_PSEUDO = {"USER", "UID", "LEVEL", "SESSIONTIMEZONE", "DBTIMEZONE", "ORA_ROWSCN", "CONNECT_BY_ISLEAF",
           "CONNECT_BY_ISCYCLE", "ORA_INVOKING_USER"}


def test_every_column_each_expression_class_renders_for_oracle_is_authorized_or_refused():
    """The sweep, for columns: every sqlglot expression class as one call in a statement over `T`, whose columns
    `C0`...`C9` the grant lists. Either the statement is refused, or every name Oracle reads in its rendering, read back
    by Oracle's parser, is one of those columns or a word Oracle answers itself; and every call the rendering names was
    asked of the source."""
    from mnemiq.sql.authz_guard import check_access

    visible = {"T": {f"C{index}" for index in range(10)}}
    logging.disable(logging.WARNING)
    try:
        wrong, approved = [], 0
        for cls in _every_expression_class():
            try:
                node = _one_of(cls)
                statement = exp.select(exp.alias_(node, "X")).from_("T")
                text = statement.sql(dialect="oracle")
            except Exception:
                continue
            adapter = _ByName()
            try:
                called = called_names(statement, "oracle")
            except UnreadableCalls:
                continue  # refused: `check_unmodelled_calls` reads the same
            inventory = inventory_from(adapter, called=called)
            if check_access(statement, visible, "oracle") is not None:
                continue
            if check_unmodelled_calls(statement, inventory, "oracle") is not None:
                continue
            approved += 1
            received = parse_one(text, read="oracle")
            read = {column.name for column in received.find_all(exp.Column) if not isinstance(column.this, exp.Star)}
            qualifiers = {column.table for column in received.find_all(exp.Column) if column.table}
            if not read <= visible["T"] | _PSEUDO | {"X"} or not qualifiers <= {"T"} or not called <= adapter.asked[-1]:
                wrong.append((cls.__name__, text, sorted(read - visible["T"] - _PSEUDO)))
    finally:
        logging.disable(logging.NOTSET)
    assert approved > 300, approved
    assert wrong == [], wrong


# --- a qualified call no source placed, with no adapter ----------------------------------------------------------------


@pytest.mark.parametrize(("sql", "subject"), [
    ("SELECT OTHER.UPPER(REGION) AS R FROM ORDERS", "other.upper"),
    ("SELECT DBMS_RANDOM.STRING('a', 3) AS S FROM ORDERS", "dbms_random.string"),
    ("SELECT DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS", "dbms_lob.substr"),
])
def test_on_oracle_a_qualified_call_no_source_placed_is_refused_whatever_the_inventory(sql, subject):
    """With no adapter, or an inventory that answers for the whole source: nothing placed the call."""
    verdict = _decide(sql, None)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_CALL, verdict
    assert verdict.subject == subject and "qualified" in verdict.message
    ast = parse_one(sql, read="oracle")
    for inventory in (None, FunctionInventory.never_asked(), FunctionInventory.of([]),
                      FunctionInventory.of([], binder_prefers_builtins=True)):
        refused = check_unmodelled_calls(ast, inventory, "oracle", "oracle")
        assert refused is not None and refused.subject == subject, inventory


def test_on_oracle_a_statement_whose_calls_cannot_be_read_is_refused_with_no_adapter():
    refused = check_unmodelled_calls(parse_one("SELECT (REGION).UPPER() FROM ORDERS", read="oracle"), None, "oracle",
                                     "oracle")
    assert refused is not None and refused.code is RefusalCode.UNRESOLVABLE_CALLS, refused


def test_on_oracle_an_unqualified_builtin_is_still_decided_with_no_adapter():
    assert not isinstance(_decide("SELECT UPPER(REGION) AS R FROM ORDERS", None), Refusal)


# --- PostgreSQL and DuckDB, as before -------------------------------------------------------------------------------

# The reading every dialect but Oracle's has: each name written immediately before an open parenthesis, over the text.
_BEFORE = re.compile(r"([A-Za-z_][A-Za-z_0-9$]*)\s*\(")

_ELSEWHERE = [
    ("postgres", "SELECT id FROM claim WHERE note ~ 'x(' AND lower(note) = 'a'"),
    ("postgres", "SELECT id FROM claim WHERE tags @> ARRAY['a'] AND upper(note) = 'b'"),
    ("postgres", "SELECT pg_catalog.upper(note), other.median(id) FROM claim"),
    ("postgres", "SELECT date_trunc('day', created_at), count(*) FROM claim GROUP BY 1"),
    ("duckdb", "SELECT id // 2 AS half, lower(note) AS n FROM claim"),
    ("duckdb", "SELECT len(note), 'Mr. Smith (VIP)' AS t FROM claim"),
]


@pytest.mark.parametrize(("dialect", "sql"), _ELSEWHERE)
def test_postgresql_and_duckdb_read_a_statement_as_before(dialect, sql):
    ast = parse_one(sql, read=dialect)
    assert called_names(ast, dialect, dialect) == frozenset(
        name.lower() for name in _BEFORE.findall(ast.sql(dialect=dialect)))


@pytest.mark.parametrize("dialect", ["postgres", "duckdb", None])
def test_a_stored_expression_elsewhere_is_read_as_before(dialect):
    for expression in ['"APP"."VC_UDF"("ID")', "lower(note) || 'x(y'", "id // 2", "note ~ 'a('"]:
        assert names_called_in(expression, dialect) == frozenset(
            name.lower() for name in _BEFORE.findall(expression.replace('"', "")))


@pytest.mark.parametrize(("dialect", "body"), [
    ("postgres", "SELECT id FROM claim WHERE note ~ 'x' AND lower(note) = 'a'"),
    ("postgres", "SELECT id FROM claim WHERE tags @> ARRAY['a'] AND lower(note) = 'a'"),
    ("duckdb", "SELECT id // 2 AS id, lower(note) AS n FROM claim"),
], ids=["postgres-regex-match", "postgres-contains", "duckdb-integer-division"])
def test_a_view_body_is_read_in_its_own_dialect(dialect, body):
    """The lineage of a statement reading the view is what it was: the body's calls unconfirmed, never an exception."""
    views = {"claim_view": ViewDefinition(object_id="claim_view", definition=body, dialect=dialect)}
    verdict = decide("SELECT id FROM claim_view", {"claim_view": {"id"}, "claim": {"id", "note", "tags"}},
                     dialect=dialect, target=dialect, views=views)
    assert not isinstance(verdict, Refusal), verdict
    assert verdict.lineage.completeness == "incomplete"
    assert verdict.lineage.reasons == ["function-inventory-never-asked", "unconfirmed-function-identity",
                                       "view-inventory-never-asked"]


def test_a_view_body_is_read_in_the_dialect_its_source_stores_it_in(monkeypatch):
    import mnemiq.sql.functions as functions

    read_as, read = [], functions.names_called_in

    def spy(expression, dialect=None):
        read_as.append(dialect)
        return read(expression, dialect)

    monkeypatch.setattr(functions, "names_called_in", spy)
    for dialect in ("postgres", "duckdb"):
        views = {"claim_view": ViewDefinition(object_id="claim_view", definition="SELECT lower(note) AS id FROM claim",
                                              dialect=dialect)}
        decide("SELECT id FROM claim_view", {"claim_view": {"id"}, "claim": {"id", "note"}}, dialect=dialect,
               target=dialect, views=views)
    assert read_as == ["postgres", "duckdb"]


def test_an_oracle_view_body_whose_calls_cannot_be_read_is_unconfirmed_never_an_exception():
    views = {"ORDERS_V": ViewDefinition(object_id="ORDERS_V", definition='SELECT ("ID").UDF() AS ID FROM ORDERS',
                                        dialect="oracle")}
    verdict = decide("SELECT ID FROM ORDERS_V", {"ORDERS_V": {"ID"}, **VISIBLE}, dialect="oracle", target="oracle",
                     views=views)
    assert not isinstance(verdict, Refusal), verdict
    assert verdict.lineage.completeness != "complete"


def test_an_inventory_asked_by_name_is_asked_about_the_names_the_rendering_sends():
    adapter = _ByName()
    inventory_from(adapter, called=_called("SELECT LOWER_HEX(NOTE) AS H FROM ORDERS"))
    assert {"lower", "hex"} <= adapter.asked[-1]

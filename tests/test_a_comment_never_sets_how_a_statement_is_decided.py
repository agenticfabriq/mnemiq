"""A comment never sets how a statement is decided.

A statement, a row filter, a view's body, or SQL Superset holds is refused, on every engine and in both deciders,
where its text holds a directive sqlglot's parser reads from a comment anywhere (its metadata marker `sqlglot.meta`,
or `sqlglot.anonymous`; in a comment of any syntax the dialect has, in a quoted name, in a literal), where its parse
holds one on a node (the parser can put it together from text that does not hold it), and where its parse holds, on
any node, a value the parser was not measured to set on that kind of node, or a call's name on any call; the value
simplifying an index puts is accepted on any node but a name or a query. A read or a write refused for a directive is
refused with a request to remove it, wherever a value stands, and one refused for a value alone as a statement mnemiq
cannot read as written. mnemiq reads its own marks by type, so no value a text sets is ever read as one. Every other
comment is accepted.

`claim` is granted, `vault` is in the source and granted to no one.
"""
from __future__ import annotations

import pytest
import sqlglot

from mnemiq.authz.grants import GrantSet
from mnemiq.contract import ViewDefinition
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode

GRANT = {"claim": {"id", "amount", "note"}}
SCHEMA = {"claim": {"id", "amount", "note"}, "vault": {"id", "pin"}}
ENGINES = ["duckdb", "postgres", "oracle"]
# Keys of any kind: names of no meaning, the parser's own places, a key of sqlglot's own its optimizer reads, keys its
# parser sets itself on some kinds of node.
KEYS = ["k", "q", "w", "start", "end", "line", "col", "case_sensitive", "nonnull", "top"]
POSITION_KEYS = ["start", "end", "line", "col"]
# A comment at each kind of node a key is read from: the root of a set operation, a column, a column's name, a table,
# its alias, a derived table, a WHERE conjunct, the LIMIT, a sort key, a join.
PLACES = [
    "SELECT id FROM claim UNION {M} SELECT id FROM claim LIMIT 5",
    "SELECT c.id {M} FROM claim c",
    "SELECT c. {M} id FROM claim c",
    "SELECT c.id FROM claim {M} c",
    "SELECT c.id FROM claim AS {M} c",
    "SELECT x.note FROM (SELECT id, note FROM claim) {M} x",
    "SELECT id FROM claim WHERE (id > 0) {M} AND (amount > 0)",
    "SELECT id FROM claim LIMIT 5 {M}",
    "SELECT c.amount FROM claim c ORDER BY c. {M} amount DESC NULLS FIRST LIMIT 5",
    "SELECT c.id FROM claim c JOIN claim d {M} ON c.id = d.id",
]
WRITES = [
    "UPDATE claim SET note = 'x' WHERE (id > 0) {M} AND (amount > 0)",
    "DELETE FROM claim WHERE (id > 0) {M} AND (amount > 0)",
    "INSERT INTO claim (id, amount) SELECT id, amount FROM claim WHERE (id > 0) {M} AND (amount > 0)",
    "UPDATE {M} claim SET note = 'x' WHERE id = 1",
]


def _spelled(text: str, engine: str) -> str:
    """`text` with the names as `engine` stores them: Oracle's upper case outside literals, quoted names and
    comments."""
    if engine != "oracle":
        return text
    out: list[str] = []
    i, quote = 0, None
    while i < len(text):
        if text.startswith("/*", i) and quote is None:
            end = text.index("*/", i) + 2
            out.append(text[i:end])
            i = end
            continue
        char = text[i]
        if char in "'\"" and quote in (None, char):
            quote = None if quote else char
        out.append(char if quote or char in "'\"" else char.upper())
        i += 1
    return "".join(out)


def _names(engine: str, names: dict) -> dict:
    return {k.upper(): {c.upper() for c in v} for k, v in names.items()} if engine == "oracle" else names


def _policy(engine: str, *, filtered: bool) -> AccessPolicy:
    filters = {"claim": "amount > 0"} if filtered else {}
    if engine == "oracle":
        filters = {k.upper(): v.upper() for k, v in filters.items()}
    return AccessPolicy(row_filters=filters, policy_schema=_names(engine, SCHEMA))


def _read(text: str, engine: str, *, filtered: bool = False, target: str | None = None):
    target = target or engine
    return decide(_spelled(text, target), _names(target, GRANT), dialect=engine, target=target,
                  policy=_policy(target, filtered=filtered))


def _write(text: str, engine: str, *, filtered: bool = False):
    grant = _names(engine, GRANT)
    return decide_write(_spelled(text, engine), grant, GrantSet(frozenset(grant), writable=frozenset(grant)),
                        policy=_policy(engine, filtered=filtered), dialect=engine, target=engine,
                        writes_enabled=True)


def _refused_for_its_comment(verdict) -> bool:
    return (isinstance(verdict, Refusal) and verdict.code is RefusalCode.PARSE_ERROR
            and "comment" in verdict.message.lower())


def _refused_as_unreadable(verdict) -> bool:
    return (isinstance(verdict, Refusal) and verdict.code is RefusalCode.PARSE_ERROR
            and verdict.message == "mnemiq cannot read this statement as written. Write it another way.")


def _no_mechanism(message: str) -> bool:
    return not any(word in message.lower() for word in ("sqlglot", "meta", "mark", "parser"))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("filtered", [False, True])
def test_a_statement_with_a_marker_comment_beside_a_condition_is_refused(engine, filtered):
    """Refused with a sentence that names no mechanism; the same statement without the comment is approved."""
    verdict = _read("SELECT id FROM claim WHERE (id > 0) /* sqlglot.meta k=v */ AND (amount > 0)", engine,
                    filtered=filtered)
    assert _refused_for_its_comment(verdict), verdict
    assert _no_mechanism(verdict.message), verdict.message
    assert isinstance(_read("SELECT id FROM claim WHERE (id > 0) AND (amount > 0)", engine, filtered=filtered),
                      Approved)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("statement", WRITES)
def test_a_write_with_a_marker_comment_is_refused(engine, filtered, statement):
    verdict = _write(statement.format(M="/* sqlglot.meta k=v */"), engine, filtered=filtered)
    assert _refused_for_its_comment(verdict), verdict
    assert _no_mechanism(verdict.message), verdict.message


@pytest.mark.parametrize("engine", ENGINES)
def test_without_the_comment_the_writes_are_decided_as_before(engine):
    for statement in WRITES:
        verdict = _write(statement.format(M=""), engine)
        assert isinstance(verdict, ApprovedWrite), (statement, verdict)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("place", PLACES)
def test_a_comment_setting_any_value_on_any_node_is_refused(key, place):
    for value in ("=7", "=true", "", "=x,k2=1"):
        verdict = _read(place.format(M=f"/* sqlglot.meta {key}{value} */"), "duckdb")
        assert _refused_for_its_comment(verdict), (place, key, value, verdict)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("key", ["k", "q", "start", "end", "nonnull"])
def test_on_every_engine_and_under_a_row_filter(engine, key):
    for place in PLACES:
        for filtered in (False, True):
            verdict = _read(place.format(M=f"/* sqlglot.meta {key}=1 */"), engine, filtered=filtered)
            assert _refused_for_its_comment(verdict), (engine, place, key, filtered, verdict)


@pytest.mark.parametrize("dialect,target", [("duckdb", "postgres"), ("postgres", "duckdb"), ("duckdb", "oracle"),
                                            ("postgres", "oracle")])
def test_a_statement_written_for_another_engine(dialect, target):
    for key in ("k", "q", "start"):
        for place in PLACES:
            verdict = _read(place.format(M=f"/* sqlglot.meta {key}=1 */"), dialect, target=target)
            assert _refused_for_its_comment(verdict), (place, key, verdict)


@pytest.mark.parametrize("engine,text", [
    # the marker anywhere in the comment, in each comment syntax, alone or with no value
    ("duckdb", "SELECT id FROM claim UNION /* a note, then sqlglot.meta q=7 */ SELECT id FROM claim LIMIT 5"),
    ("duckdb", "SELECT id FROM claim UNION -- sqlglot.meta q=7\n SELECT id FROM claim LIMIT 5"),
    ("duckdb", "SELECT c. /* sqlglot.meta */ id FROM claim c"),
    ("duckdb", "SELECT c. /*sqlglot.meta*/ id FROM claim c"),
    ("duckdb", "SELECT c.id /* sqlglot.metadata */ FROM claim c"),
    # behind another comment on the same word
    ("duckdb", "SELECT id FROM claim UNION /* a note */ /* sqlglot.meta q=7 */ SELECT id FROM claim LIMIT 5"),
    ("duckdb", "SELECT id /* a note */ -- sqlglot.meta q=7\n FROM claim"),
    # nested, where the dialect nests comments
    ("duckdb", "SELECT c.id /* a /* sqlglot.meta q=7 */ b */ FROM claim c"),
    ("postgres", "SELECT c.id /* a /* sqlglot.meta q=7 */ b */ FROM claim c"),
    # before the statement, after it, and after its semicolon
    ("duckdb", "/* sqlglot.meta q=7 */ SELECT id FROM claim"),
    ("duckdb", "SELECT id FROM claim /* sqlglot.meta q=7 */"),
    ("duckdb", "SELECT id FROM claim; /* sqlglot.meta q=7 */"),
    ("duckdb", "SELECT id FROM claim -- sqlglot.meta q=7"),
    # an Oracle hint holding it
    ("oracle", "SELECT /*+ PARALLEL(4) sqlglot.meta q=7 */ c.id FROM claim c"),
    # MySQL's own comment syntax, read by MySQL's tokenizer
    ("mysql", "SELECT id FROM claim UNION # sqlglot.meta q=7\n SELECT id FROM claim LIMIT 5"),
])
def test_however_the_comment_is_written(engine, text):
    verdict = _read(text, engine)
    assert _refused_for_its_comment(verdict), verdict


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("text", [
    "SELECT id FROM claim WHERE note = '/* sqlglot.meta q=7 */'",
    "SELECT id FROM claim WHERE note = 'sqlglot.meta'",
    "SELECT id AS \"sqlglot.meta q\" FROM claim",
    "SELECT id FROM claim AS \"/* sqlglot.meta k=v */\"",
])
def test_the_marker_in_a_literal_or_a_quoted_name_is_refused(engine, text):
    verdict = _read(text, engine)
    assert _refused_for_its_comment(verdict), verdict


# A quoted name read as a type is parsed again from its text, comments and all.
QUOTED_TYPES = ["DECIMAL(10 {M}, 2)", "STRUCT(a INT {M})", "NUMBER(10 {M})", "INT {M}"]
TYPED_READS = {
    "duckdb": ['SELECT CAST(amount AS "{T}") AS v FROM claim', 'SELECT amount::"{T}" AS v FROM claim',
               'SELECT TRY_CAST(amount AS "{T}") AS v FROM claim',
               'SELECT id FROM claim WHERE amount = ANY(CAST(amount AS "{T}"))',
               'SELECT CAST(amount AS STRUCT(a "{T}")) AS v FROM claim'],
    "postgres": ['SELECT CAST(amount AS "{T}") AS v FROM claim', 'SELECT amount::"{T}" AS v FROM claim',
                 'SELECT id FROM claim WHERE amount = ANY(CAST(amount AS "{T}"))'],
    "oracle": ['SELECT CAST(amount AS "{T}") AS v FROM claim',
               'SELECT id FROM claim WHERE CAST(amount AS "{T}") > 0'],
}
TYPED_WRITES = ['UPDATE claim SET note = \'x\' WHERE CAST(amount AS "{T}") > 0',
                'DELETE FROM claim WHERE CAST(amount AS "{T}") > 0',
                'INSERT INTO claim (id, amount) SELECT id, CAST(amount AS "{T}") FROM claim']


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("quoted", QUOTED_TYPES)
@pytest.mark.parametrize("filtered", [False, True])
def test_the_marker_in_a_quoted_type_is_refused(engine, quoted, filtered):
    for key in ("k=v", "start=x", "q=7", "nonnull"):
        typed = quoted.replace("{M}", f"/* sqlglot.meta {key} */")
        for form in TYPED_READS[engine]:
            verdict = _read(form.replace("{T}", typed), engine, filtered=filtered)
            assert _refused_for_its_comment(verdict), (form, typed, verdict)
        for form in TYPED_WRITES:
            verdict = _write(form.replace("{T}", typed), engine, filtered=filtered)
            assert _refused_for_its_comment(verdict), (form, typed, verdict)


@pytest.mark.parametrize("engine,text", [
    ("duckdb", "SELECT id FROM claim -- a note\n WHERE amount > 0"),
    ("duckdb", "SELECT id /* a note */ FROM claim"),
    ("duckdb", "/* a note */ SELECT id FROM claim"),
    ("duckdb", "SELECT id FROM claim /* sqlglot */"),
    ("duckdb", "SELECT id FROM claim /* sqlglot.met k=v */"),
    ("duckdb", "SELECT id FROM claim /* SQLGLOT.META k=v */"),
    ("duckdb", "SELECT id FROM claim /* sqlglot meta k=v */"),
    ("duckdb", "SELECT id FROM claim /* a /* nested */ note */"),
    ("duckdb", "SELECT id FROM claim WHERE note = 'sqlglot'"),
    ("postgres", "SELECT id FROM claim -- a note\n WHERE amount > 0"),
    ("postgres", "SELECT id /* a note */ FROM claim"),
    ("oracle", "SELECT id /* a note */ FROM claim"),
    ("oracle", "SELECT /*+ PARALLEL(4) */ c.id FROM claim c"),
    ("oracle", "SELECT c.id FROM claim c -- a note"),
    ("mysql", "SELECT id FROM claim # a note\n WHERE amount > 0"),
])
def test_every_other_comment_is_accepted(engine, text):
    verdict = _read(text, engine)
    assert isinstance(verdict, Approved), verdict


@pytest.mark.parametrize("engine,text", [
    ("duckdb", "SELECT id FROM claim /* sqlglot */"),
    ("duckdb", "SELECT id FROM claim /* SQLGLOT.META k=v */"),
    ("duckdb", "SELECT id FROM claim /* sqlglot meta k=v */"),
    ("duckdb", "SELECT id /* a /* nested */ note */ FROM claim"),
    ("oracle", "SELECT /*+ PARALLEL(4) */ c.id FROM claim c"),
])
def test_the_parser_reads_no_value_from_an_accepted_comment(engine, text):
    """What is accepted is what the parser reads no value from: every node's values are its place alone."""
    tree = sqlglot.parse_one(text, read=engine)
    assert all(set(node.meta) <= set(POSITION_KEYS) and all(type(v) is int for v in node.meta.values())
               for node in tree.walk()), [(type(n).__name__, n.meta) for n in tree.walk() if n.meta]


@pytest.mark.parametrize("engine,text", [
    ("duckdb", "SELECT id FROM claim UNION /* a note, then sqlglot.meta q=7 */ SELECT id FROM claim LIMIT 5"),
    ("duckdb", "SELECT c. /* sqlglot.meta */ id FROM claim c"),
    ("duckdb", "SELECT c.id /* a /* sqlglot.meta q=7 */ b */ FROM claim c"),
    ("duckdb", "SELECT c. /* sqlglot.meta start=1,end=0 */ id FROM claim c"),
    ("duckdb", "SELECT id FROM claim UNION /* a note */ /* sqlglot.meta q=7 */ SELECT id FROM claim LIMIT 5"),
    ("mysql", "SELECT id FROM claim UNION # sqlglot.meta q=7\n SELECT id FROM claim LIMIT 5"),
    ("oracle", "SELECT c.id FROM claim c WHERE (id > 0) /* sqlglot.meta k=v */ AND 1 = 1"),
])
def test_the_parser_reads_values_from_a_refused_comment(engine, text):
    """What is refused is what the parser reads values from: a key that is no place, or a place that is no int."""
    tree = sqlglot.parse_one(text, read=engine)
    assert any(set(node.meta) - set(POSITION_KEYS) or any(type(v) is not int for v in node.meta.values())
               for node in tree.walk())


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_row_filter_holding_such_a_comment_is_not_a_valid_predicate(engine):
    for filt, valid in (("amount > 0 AND (id > 0) /* sqlglot.meta k=v */", False), ("amount > 0 AND (id > 0)", True),
                        ("amount > 0 /* a note */", True)):
        policy = AccessPolicy(row_filters={"claim": filt}, policy_schema=SCHEMA)
        read = decide("SELECT id FROM claim", GRANT, dialect=engine, target=engine, policy=policy)
        write = decide_write("UPDATE claim SET note = 'x' WHERE id = 1", GRANT,
                             GrantSet(frozenset(GRANT), writable=frozenset(GRANT)), policy=policy, dialect=engine,
                             target=engine, writes_enabled=True)
        for verdict in (read, write):
            invalid = isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER
            assert invalid is not valid, (filt, verdict)
        assert isinstance(read, Approved) is valid, (filt, read)


def test_a_view_whose_body_holds_such_a_comment_cannot_be_read():
    policy = AccessPolicy(row_filters={"vault": "pin > '0'"}, policy_schema={**SCHEMA, "v": {"id"}})
    for body, readable in (("SELECT id FROM claim WHERE (id > 0) /* sqlglot.meta k=v */ AND 1 = 1", False),
                           ("SELECT id FROM claim WHERE (id > 0) /* a note */ AND 1 = 1", True)):
        views = {"v": ViewDefinition(object_id="v", dialect="duckdb", definition=body)}
        verdict = decide("SELECT id FROM v", {"v": {"id"}}, dialect="duckdb", target="duckdb", policy=policy,
                         views=views)
        if readable:
            assert isinstance(verdict, Approved), verdict
        else:
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNRESOLVABLE_VIEW, verdict


def test_superset_s_text_holding_such_a_comment_is_not_read(superset_oracle):
    from mnemiq.superset.names import UnreadableStatement, for_superset, from_superset

    for text in ("SELECT c.ID FROM APP. /* sqlglot.meta start=1,end=0 */ CLAIM c",
                 "SELECT c.ID FROM APP. /* sqlglot.meta start=x,end=y */ CLAIM c",
                 "SELECT c.ID /* sqlglot.meta k=v */ FROM APP.CLAIM c"):
        for rewrite in (for_superset, from_superset):
            with pytest.raises(UnreadableStatement):
                rewrite(text)
    assert from_superset("SELECT c.ID /* a note */ FROM APP.CLAIM c") == 'SELECT c.ID /* a note */ FROM "APP"."CLAIM" c'


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
def test_the_statement_superset_says_it_runs_holding_such_a_comment_is_not_read(dialect):
    from mnemiq.superset.adapter import _outer_limit
    from mnemiq.superset.executed import _statement
    from mnemiq.superset.names import RefusedStatement

    with pytest.raises(RefusedStatement):
        _statement("SELECT c.id FROM claim c WHERE (c.id > 0) /* sqlglot.meta k=v */ AND 1 = 1", dialect, unread="x")
    assert _statement("SELECT c.id FROM claim c /* a note */", dialect, unread="x") is not None
    assert _outer_limit("SELECT id FROM claim UNION /* sqlglot.meta q=7 */ SELECT id FROM claim", dialect) is None
    assert _outer_limit("SELECT id FROM claim /* a note */", dialect) == 1000


# The parser puts the marker together from text that holds no part of it whole: a quoted type joined at a dot to a
# quoted name is read again as one type, and a VECTOR's element type is read from a literal's decoded text.
JOINED = '"DECIMAL(10 /* sqlglot"."meta {K} */, 2)"'
DECODED = r"VECTOR(E'DECIMAL(10 /* sqlglot.met\a {K} */, 2)', 3)"
ASSEMBLED_READS = ["SELECT CAST(amount AS {T}) AS v FROM claim", "SELECT id FROM claim WHERE CAST(amount AS {T}) IS NOT NULL"]
ASSEMBLED_WRITES = ["UPDATE claim SET note = 'x' WHERE CAST(amount AS {T}) IS NOT NULL",
                    "DELETE FROM claim WHERE CAST(amount AS {T}) IS NOT NULL"]


@pytest.mark.parametrize("engine,typed,sets_values", [
    ("duckdb", JOINED, True), ("oracle", JOINED, True), ("postgres", JOINED, False),
    ("duckdb", DECODED, True), ("postgres", DECODED, True), ("oracle", DECODED, False),
])
@pytest.mark.parametrize("key", ["nonnull", "top", "k"])
@pytest.mark.parametrize("filtered", [False, True])
def test_a_marker_the_parser_puts_together_is_refused(engine, typed, sets_values, key, filtered):
    """Where the parser reads the marker so, the statement is refused as one that holds it; where it does not
    (PostgreSQL reads the joined names as a field, Oracle reads no such literal), the statement is refused for what it
    is."""
    for forms, decided in ((ASSEMBLED_READS, _read), (ASSEMBLED_WRITES, _write)):
        for form in forms:
            text = form.replace("{T}", typed.replace("{K}", key))
            assert "sqlglot.meta" not in text
            verdict = decided(text, engine, filtered=filtered)
            if sets_values:
                assert _refused_for_its_comment(verdict), (text, verdict)
            else:
                assert isinstance(verdict, Refusal), (text, verdict)


@pytest.mark.parametrize("engine", ["duckdb", "oracle"])
def test_a_quoted_type_the_engine_prints_bare_is_decided_as_printed(engine):
    """sqlglot prints a quoted type it cannot read as written, unquoted, so the text that runs reads what the quoted
    name spelled: that rendering is decided again, and a read of a table no one is granted in it is refused."""
    text = 'SELECT CAST(id AS "x) AS v, (SELECT max(pin) FROM vault) AS w, CAST(id AS INT") AS v FROM claim'
    for filtered in (False, True):
        verdict = _read(text, engine, filtered=filtered)
        assert isinstance(verdict, Refusal), verdict
        assert verdict.code in (RefusalCode.UNAUTHORIZED_TABLE, RefusalCode.UNKNOWN_TABLE), verdict


# Where the parser reads the marker it puts together, then moves or drops the comment that held it: a qualified call, a
# lambda's parameter, a property's key, inside either of the types above.
DROPPED = ["x {C}.f()", "x {C}.abs()", "x {C}.a.upper()", "list_transform(l, x {C} -> x)", "STRUCT_PACK(x {C} := 1)"]
COMMENTS = {JOINED: '/* sqlglot"."meta {K} */', DECODED: "/* sqlglot.met\\a {K} */"}


def _typed(typed: str, shape: str, key: str) -> str:
    return typed.replace('"DECIMAL(10 /* sqlglot"."meta {K} */, 2)"', '"DECIMAL({P}, 2)"').replace(
        "E'DECIMAL(10 /* sqlglot.met\\a {K} */, 2)'", "E'DECIMAL({P}, 2)'").replace(
        "{P}", shape.replace("{C}", COMMENTS[typed].replace("{K}", key)))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("typed", [JOINED, DECODED])
@pytest.mark.parametrize("shape", DROPPED)
@pytest.mark.parametrize("key", ["nonnull", "top", "k"])
def test_a_marker_the_parser_puts_together_and_drops_is_refused(engine, typed, shape, key):
    """Where sqlglot's own parser keeps the marker on a node, the statement is refused as one that holds it; where it
    drops the comment but keeps a value it set, as one mnemiq cannot read as written; where it sets none, the statement
    is decided as the same statement whose text could not spell the marker."""
    for forms, decided in ((ASSEMBLED_READS, _read), (ASSEMBLED_WRITES, _write)):
        for form in forms:
            text = form.replace("{T}", _typed(typed, shape, key))
            assert "sqlglot.meta" not in text
            try:
                nodes = list(sqlglot.parse_one(text, read=engine).walk())
            except sqlglot.errors.SqlglotError:
                nodes = []
            held = any("sqlglot.meta" in comment for node in nodes for comment in node.comments or ())
            sets = any(k not in POSITION_KEYS for node in nodes for k in node.meta)
            verdict = decided(text, engine)
            if held:
                assert _refused_for_its_comment(verdict), (text, verdict)
            elif sets:
                assert _refused_as_unreadable(verdict) and _no_mechanism(verdict.message), (text, verdict)
            else:
                same = decided(text.replace("sqlglot", "sqlglut"), engine)
                assert type(verdict) is type(same) and getattr(verdict, "code", None) == getattr(same, "code", None), (
                    text, verdict, same)


# The other directive sqlglot's parser reads from a comment: after a call, build it as a call of no known meaning.
ANONYMOUS_READS = ["SELECT COUNT(id) /* sqlglot.anonymous */ AS n FROM claim",
                   "SELECT id FROM claim WHERE ABS(amount) /* sqlglot.anonymous */ > 0",
                   "SELECT id FROM claim WHERE note = 'sqlglot.anonymous'",
                   'SELECT id AS "sqlglot.anonymous" FROM claim']
ANONYMOUS_WRITES = ["UPDATE claim SET note = 'x' WHERE ABS(amount) /* sqlglot.anonymous */ > 0",
                    "DELETE FROM claim WHERE note = 'sqlglot.anonymous'"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("filtered", [False, True])
def test_the_anonymous_directive_is_refused_as_the_marker_is(engine, filtered):
    """Anywhere in a statement, in a comment, a literal or a quoted name, as text holding the metadata marker is; the
    same statements without it are decided as before."""
    for text in ANONYMOUS_READS:
        verdict = _read(text, engine, filtered=filtered)
        assert _refused_for_its_comment(verdict) and _no_mechanism(verdict.message), (text, verdict)
    for text in ANONYMOUS_WRITES:
        assert _refused_for_its_comment(_write(text, engine, filtered=filtered)), text
    assert isinstance(_read("SELECT COUNT(id) AS n FROM claim", engine, filtered=filtered), Approved)
    assert isinstance(_read("SELECT id FROM claim WHERE ABS(amount) /* a note */ > 0", engine, filtered=filtered),
                      Approved)


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_row_filter_holding_the_anonymous_directive_is_not_a_valid_predicate(engine):
    policy = AccessPolicy(row_filters={"claim": "ABS(amount) /* sqlglot.anonymous */ > 0"}, policy_schema=SCHEMA)
    verdict = decide("SELECT id FROM claim", GRANT, dialect=engine, target=engine, policy=policy)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.INVALID_ROW_FILTER, verdict


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("typed", ['"DECIMAL(ABS(1) /* sqlglot"."anonymous */, 2)"',
                                   r"VECTOR(E'DECIMAL(ABS(1) /* sqlglot.anonymou\s */, 2)', 3)"])
def test_the_anonymous_directive_the_parser_puts_together_is_refused_or_reads_nothing(engine, typed):
    """Where the parser puts the directive together and keeps it on a node, the statement is refused as one that holds
    it; where it keeps it on none, the statement is decided as the same statement whose text could not spell it."""
    for forms, decided in ((ASSEMBLED_READS, _read), (ASSEMBLED_WRITES, _write)):
        for form in forms:
            text = form.replace("{T}", typed)
            assert "sqlglot.anonymous" not in text
            try:
                nodes = list(sqlglot.parse_one(text, read=engine).walk())
            except sqlglot.errors.SqlglotError:
                nodes = []
            held = any("sqlglot.anonymous" in comment for node in nodes for comment in node.comments or ())
            verdict = decided(text, engine)
            if held:
                assert _refused_for_its_comment(verdict), (text, verdict)
            else:
                same = decided(text.replace("sqlglot", "sqlglut"), engine)
                assert type(verdict) is type(same) and getattr(verdict, "code", None) == getattr(same, "code", None), (
                    text, verdict, same)


# A statement whose parse holds a value alone on one node, walked first, and the marker on another.
SPLIT = ['"DECIMAL(STRUCT(1 /* sqlglot"."meta k */ AS a), 2)"', '"DECIMAL(10 /* sqlglot"."meta k */, 2)"']


@pytest.mark.parametrize("engine", ["duckdb", "oracle"])
def test_a_statement_holding_the_marker_is_refused_for_it_wherever_a_value_stands(engine):
    value, marker = SPLIT
    for text, decided in (
            (f"SELECT CAST(amount AS {value}) AS v, CAST(amount AS {marker}) AS w FROM claim", _read),
            (f"SELECT CAST(amount AS {marker}) AS w, CAST(amount AS {value}) AS v FROM claim", _read),
            (f"SELECT CAST(amount AS {value}) AS v FROM claim WHERE id IN (SELECT CAST(amount AS {marker}) FROM claim)",
             _read),
            (f"UPDATE claim SET note = CAST(amount AS {value}) WHERE id IN (SELECT CAST(amount AS {marker}) FROM claim)",
             _write)):
        assert "sqlglot.meta" not in text
        verdict = decided(text, engine)
        assert _refused_for_its_comment(verdict), (text, verdict)

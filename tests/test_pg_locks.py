"""The statements that lock what a statement sent through DuckDB reads on its PostgreSQL source, the rule for which
relations are locked, and how the call goes on where a lock is not to be had (`mnemiq.adapters.pg_locks`, and `_Locks`
in `mnemiq.adapters.call_locks`), without a server. What they do on one is
`tests/test_what_is_checked_of_a_table_holds_until_the_statement_has_run.py`'s."""

from __future__ import annotations

import contextlib
import re
import subprocess
import sys
import threading
import time
import types

import duckdb
import pytest

import mnemiq.adapters.duckdb as duckdb_module
from mnemiq.adapters import call_locks, pg_locks, pg_projection
from mnemiq.adapters.base import NoConnectionInTime, SourceNotReached, SourceStoppedAnswering
from mnemiq.adapters.pg_locks import Relation
from mnemiq.duckdb_extensions import connect_duckdb
from tests import duckdb_statement_forms as forms


def _relation(oid: int = 20000, kind: str = "r", may_select: bool = True, may_use: bool = True,
              has_children: bool = False) -> Relation:
    return Relation(oid, kind, may_select, may_use, has_children)


@pytest.mark.parametrize(("setting", "ms"), [("0", 0), ("500ms", 500), ("2s", 2000), ("1min", 60_000), ("1h", 3_600_000),
                                             ("1d", 86_400_000), ("250", 250), ("", None), ("2 s", None), ("-1", None)])
def test_a_lock_timeout_is_read_as_postgresql_writes_it(setting, ms):
    assert pg_locks.lock_timeout_ms(setting) == ms


def test_the_first_locks_are_refused_once_the_transaction_has_a_snapshot():
    """What PostgreSQL refuses in a transaction that has a snapshot comes before the lock, in one string, so the locks
    are taken only where whatever is read next sets the snapshot; the connection's own wait is given back after."""
    assert pg_locks.first_lock_statement([("public", "t"), ("a", 'we"ird')], 500, 2000) == (
        'SET TRANSACTION NOT DEFERRABLE; SET LOCAL lock_timeout = 500; LOCK TABLE "a"."we""ird", "public"."t" IN ACCESS '
        "SHARE MODE; SET LOCAL lock_timeout = 2000")
    assert pg_locks.first_lock_statement([("public", "t")], 500, None).endswith("; SET LOCAL lock_timeout TO DEFAULT")


def test_a_relation_lock_table_does_not_take_is_locked_by_a_parse_and_its_partitions_with_it():
    """A table the role may read whole by LOCK TABLE, which takes what inherits from it too; any other relation, and each
    child named, by the parse of a statement naming it alone; a partitioned table's partitions by the function that
    walks them, by its oid, which asks nothing of them."""
    relations = {("public", "whole"): _relation(1), ("public", "v"): _relation(2, "v"),
                 ("public", "m"): _relation(3, "m"), ("public", "f"): _relation(4, "f"),
                 ("public", "some"): _relation(5, may_select=False),
                 ("public", "parts"): _relation(6, "p", may_select=False, has_children=True)}
    said = pg_locks.later_lock_statement(relations, 500, 0).split("; ")
    assert said[:-2] == [
        "SET LOCAL lock_timeout = 500", 'LOCK TABLE "public"."whole" IN ACCESS SHARE MODE',
        'PREPARE mnemiq_lock AS SELECT 1 FROM ONLY "public"."f", ONLY "public"."m", ONLY "public"."parts", ONLY '
        '"public"."some", ONLY "public"."v"', "DEALLOCATE mnemiq_lock"]
    assert said[-2].startswith("WITH RECURSIVE beneath(oid)") and "pg_catalog.pg_partition_tree(" in said[-2]
    assert said[-1] == "SET LOCAL lock_timeout = 0"
    assert pg_locks.children_lock_statement([("kids", "k"), ("app", "j")], None, 0) == (
        'PREPARE mnemiq_lock AS SELECT 1 FROM ONLY "app"."j", ONLY "kids"."k"; DEALLOCATE mnemiq_lock')
    # On a later statement of a string the connection waits for a lock as it does for anything else.
    assert pg_locks.later_lock_statement({("public", "whole"): _relation(1)}, None, 0) == (
        'LOCK TABLE "public"."whole" IN ACCESS SHARE MODE')


@pytest.mark.parametrize("statement", [
    pg_locks.first_lock_statement([("s", "t")], 500, 0),
    pg_locks.later_lock_statement({("s", "t"): _relation(kind="p", may_select=False)}, 500, 0),
    pg_locks.children_lock_statement([("s", "k")], 500, 0), pg_locks.children_statement([20000], [20001], only_these=True), pg_locks.relations_statement(["t", "a\nb"], "c.relkind OPERATOR(pg_catalog.=) 'r'"),
    pg_locks.comparison_statement({("a\\b", "t"): _relation()}, {("a\\b", "t", "c"): 23}, [20001]),
    pg_locks.comparison_statement({("s", "t"): _relation()}, {("s", "t", "c"): 1700}, digits={("s", "t", "c"): "pg_catalog.numeric"})],
    ids=["first", "later", "children's", "children", "relations", "comparison", "comparison of digits"])
def test_every_function_type_and_operator_the_statements_name_is_pg_catalogs(statement):
    """Read off the text, a constant or a quoted name of it put aside: whatever opens a parenthesis is a keyword, a part
    of the statement by its alias, or a function of `pg_catalog`'s, and each cast is to a type of its or a quoted
    relation's row."""
    text = re.sub(r"'(?:[^']|'')*'", "''", statement)
    text = re.sub(r'"(?:[^"]|"")*"', '""', text)
    unqualified = set(re.findall(r"(?<![\w.])(\w+)\(", text)) - {"CAST", "OPERATOR", "EXISTS", "locked", "beneath", "held", "n", "LATERAL"}
    assert unqualified == set(), unqualified
    assert all(called.startswith("pg_catalog.") for called in re.findall(r"(?<![\w.])(\w+\.\w+)\(", text))
    casts = re.findall(r" AS ([\w.\"]+)\)", text)
    assert len(casts) == text.count("CAST(") and all(to.startswith(("pg_catalog.", '""')) for to in casts), casts
    if statement.startswith(("SELECT", "WITH")):
        assert re.findall(r" (?:=|<>|!=|<|>|<=|>=|\|\|) ", text) == []


NAMED = {("s", "t"): _relation(20000), ("pg_catalog", "pg_class"): _relation(1259)}


@pytest.mark.parametrize(("rows", "holds"), [
    ([(True, True, 3, 3, 0)], True),
    ([(True, True, 1, 1, 0)], True),  # PostgreSQL's own relation is not counted
    ([(False, True, 3, 3, 0)], False), ([(True, False, 3, 3, 0)], False), ([(True, True, 3, 2, 0)], False),
    ([(True, True, 3, 3, 1)], False), ([(None, True, 3, 3, 0)], False), ([(True, None, 3, 3, 0)], False),
    ([(True, True, None, None, 0)], False), ([(True, True, 3, None, 0)], False), ([(True, True, 3, 3, None)], False),
    ([(True, True, 0, 0, 0)], False),  # the relation asked about is not held
    ([], False), ([(True, True, 3, 3, 0)] * 2, False), ([(True, True, 3, 3)], False)])
def test_only_a_whole_comparison_that_shows_every_relation_as_it_was_read_counts_as_unchanged(rows, holds):
    """A comparison that shows a difference, one that came out null or did not come back, and one that covers fewer
    relations than the call holds are all a change."""
    assert pg_locks.unchanged(rows, NAMED) is holds


def _naming(text: str, lookup=("src", "app"), hidden: bool = False) -> pg_locks.Naming:
    names = call_locks._names_in(text)
    return pg_locks.Naming(pg_locks.folded(text), names.words, names.joined, lookup, hidden)


@pytest.mark.parametrize(("text", "locked", "not_locked"), [
    # the schema a bare name is looked up in, and `public`, where one named with its catalog alone is
    ("SELECT * FROM t", {"app", "public"}, {"other", 'od"d'}),
    ("SELECT * FROM T", {"app", "public"}, {"other"}),
    # and every schema whose name stands anywhere in the text, whatever it stands for there
    ("SELECT * FROM other.t", {"app", "public", "other"}, {'od"d'}),
    ("SELECT * FROM OTHER.t", {"other"}, set()), ('SELECT * FROM "od""d".t', {'od"d'}, {"other"}),
    ("SELECT 'other' FROM t", {"other"}, set()), ("SELECT 1 FROM t -- other", {"other"}, set()),
    # and every one where the table's name does not stand in the text as a name
    ("SELECT * FROM v", {"app", "public", "other", 'od"d'}, set()),
    ("SELECT * FROM tt", {"other"}, set()), ("SELECT * FROM 't'", {"other"}, set()),
    ("SELECT 1 /* t */ FROM v", {"other"}, set())])
def test_a_relation_is_locked_wherever_the_text_could_name_it(text, locked, not_locked):
    naming = _naming(text)
    assert {schema for schema in locked if naming.could_read("src", (schema, "t"), one_catalog=True)} == locked
    assert not any(naming.could_read("src", (schema, "t"), one_catalog=True) for schema in not_locked)


@pytest.mark.parametrize("lookup", [("src", "APP"), ("SRC", "app"), ("Src", "App")])
def test_the_schema_a_bare_name_is_looked_up_in_is_one_whatever_the_case_of_its_letters(lookup):
    """A manifest writes the schema and the catalog as it does, and DuckDB finds them so: of two schemas that differ in
    case alone, either could be the one."""
    naming = _naming("SELECT * FROM t", lookup=lookup)
    assert naming.could_read("src", ("app", "t"), one_catalog=False)
    assert naming.could_read("src", ("App", "t"), one_catalog=False)
    assert naming.could_read("src", ("Public", "t"), one_catalog=False)
    assert not naming.could_read("src", ("other", "t"), one_catalog=False)
    assert not naming.could_read("fb", ("app", "t"), one_catalog=False)


def test_a_catalog_of_several_is_read_only_where_its_name_stands_in_the_text_or_the_text_hides_what_it_reads():
    naming = _naming("SELECT * FROM fa.app.t", lookup=("memory", "main"))
    assert naming.could_read("fa", ("app", "t"), one_catalog=False)
    assert naming.could_read("fa", ("public", "t"), one_catalog=False)
    assert not naming.could_read("fa", ("other", "t"), one_catalog=False)
    assert not naming.could_read("fb", ("app", "t"), one_catalog=False)
    assert naming.could_read("fb", ("app", "t"), one_catalog=True)  # the only one a scan could be of
    hidden = _naming("SELECT * FROM fa.app.t", lookup=("memory", "main"), hidden=True)
    assert all(hidden.could_read(catalog, (schema, "t"), one_catalog=False)
               for catalog in ("fa", "fb") for schema in ("app", "public", "other"))
    elsewhere = _naming("SELECT * FROM fa.app.v", lookup=("memory", "main"))
    assert elsewhere.could_read("fb", ("other", "t"), one_catalog=False)


def test_the_names_of_a_statement_are_read_as_duckdb_reads_them():
    names = call_locks._names_in(
        "SELECT \"A b\", x.\"c\"\"d\", 'e', Max(f) /* g */ FROM query ( 'h' ) AS i, é.\"J\" WHERE k = $$l$$")
    assert {"a b", "x", 'c"d', "max", "f", "query", "i", "é", "j", "k"} <= names.words
    assert not names.words & {"e", "g", "h", "l"}
    assert names.joined == {("x", 'c"d'), ("é", "j")} and names.by_string and not names.worked_out
    assert names.called == {"max", "query"} and names.strings == ("e", "h", "l")
    assert call_locks._names_in("") == (frozenset(), frozenset(), False, False, frozenset(), (), (), False)


@pytest.mark.parametrize("text", [
    "SELECT * FROM query('SELECT * FROM lite.v')", "SELECT * FROM query(E'FROM lite.v')",
    "FROM query($$FROM lite.v$$) -- 'x'", "FROM query($q$FROM query('FROM query(''FROM lite.v'')')$q$)",
    "SELECT 'it''s', 1 FROM query('FROM \"LITE\".\"v\"') /* '*/"])
def test_the_names_in_the_strings_of_a_statement_and_in_the_strings_of_those_are_read_with_its_own(text):
    names = call_locks._names_with_strings(text)
    assert ("lite", "v") in names.joined and {"lite", "v", "query"} <= names.words and "query" in names.called
    assert not call_locks._names_in(text).joined


SPACES = [chr(at) for at in (0xA0, *range(0x2000, 0x200C), 0x202F, 0x205F, 0x2060, 0x3000, 0xFEFF)]


@pytest.mark.parametrize("quote", ["", '"'], ids=["alone", "in quotes"])
def test_a_name_is_read_as_duckdbs_parser_reads_it_but_for_unicodes_spaces_outside_quotes(quote):
    """Over every character past ASCII, in a name: DuckDB's parser gives the name as its tokenizer does, or takes the
    character for a space, and it is read so."""
    con, characters = duckdb.connect(), [chr(at) for at in range(128, 0x110000) if not 0xD800 <= at < 0xE000]
    parts = [characters[at:at + 5000] for at in range(0, len(characters), 5000)]

    def read(part) -> list[str] | None:
        try:
            return [column for column, *_ in con.execute(
                "SELECT " + ", ".join(f"1 AS {quote}a{one}b{quote}" for one in part)).description]
        except duckdb.Error:
            return None

    apart = [one for part in parts if read(part) != [f"a{one}b" for one in part] for one in part if read([one]) != [f"a{one}b"]]
    assert apart == ([] if quote else SPACES)
    for part in parts:
        words = call_locks._names_in("SELECT " + ", ".join(f"1 AS {quote}a{one}b{quote}" for one in part)).words
        assert words == {"select", "as", *(name for one in part for name in (("a", "b") if one in apart else (f"a{one}b",)))}


@pytest.mark.parametrize(("text", "names"), [
    ("DELETE FROM app\u00a0.t", {"app", "t"}), ("DELETE\u3000FROM t", {"t"}), ("DELETE FROM t WHERE n = '\u00a0 \u20ac'", {"t", "n"}),
    ('DELETE FROM t WHERE "a\u00a0b" = 1', {"t", "a\u00a0b"}), ("DELETE FROM t -- \u00a0", {"t"}), ("DELETE FROM /* \ufeff */ t", {"t"}),
    ("DELETE FROM t WHERE n = $$\u200b$$", {"t", "n"}), ("DELETE FROM t WHERE n = E'\\'\u00a0'", {"t", "n"}), ("DELETE FROM \u00e9.t", {"\u00e9", "t"}),
    ("DELETE FROM t WHERE \u20ac = 1", {"t", "\u20ac"}), ("DELETE FROM t WHERE e\u0301 = '\U0001f44d'", {"t", "e\u0301"})])
def test_a_unicode_space_parts_names_only_outside_strings_comments_and_quoted_names(text, names):
    assert call_locks._names_in(text).words - {"delete", "from", "where", "e"} == names


def test_a_function_that_takes_a_query_as_text_is_told_with_a_unicode_space_after_its_name():
    assert call_locks._names_in("SELECT * FROM query\u00a0(getvariable('a'))").worked_out


class _Reach:
    """A cursor's stand-in answering where a statement's names are looked up."""

    def __init__(self) -> None:
        self.sql = []

    def execute(self, sql, *args):
        self.sql.append(sql)
        return self

    def fetchone(self):
        return ("src", "app", "src.app")


def _locks(cursor=None, *, deadline=None, wait_s: float = 30.0, setup=(), limited: bool = True) -> call_locks._Locks:
    return call_locks._Locks(duckdb.connect(), cursor or _Reach(), setup, duckdb_module._CatalogueLock(),
                             duckdb_module._Waiting(deadline, None, wait_s, limited=limited))


@pytest.mark.parametrize(("text", "kind", "later", "hidden"), [
    ("SELECT * FROM t", "SELECT", False, False), ("DELETE FROM t", "DELETE", False, False),
    ("SELECT * FROM t", "SELECT", True, True), ("CALL f()", "CALL", False, True), ("EXECUTE t", "EXECUTE", False, True),
    ("SELECT * FROM t, query('x')", "SELECT", False, True), ('SELECT * FROM t, "QUERY_table" (\'x\')', "SELECT", False, True),
    ("SELECT query FROM t", "SELECT", False, False)])
def test_what_a_statement_reads_is_taken_as_hidden_wherever_its_text_need_not_show_it(text, kind, later, hidden):
    """A statement after another of its string, one of a kind other than a read or a write of rows, and one that calls a
    function taking a query or a table's name as a string."""
    locks, cursor = _locks(), _Reach()
    locks.statement(getattr(duckdb.StatementType, kind), later)
    assert locks.naming(cursor, text, listed=True).hidden is hidden


@pytest.mark.parametrize("made", [
    "VIEW v AS SELECT 1 AS id", "TEMP VIEW v AS SELECT 1 AS id", "OR REPLACE VIEW memory.main.v AS SELECT * FROM t", "MACRO m(a) AS a",
    "TEMP MACRO m(a) AS a", 'MACRO "+"(a, b) AS (SELECT max(id) FROM t)', "MACRO m(a) AS TABLE SELECT a", "FUNCTION m(a) AS a"])
def test_a_statement_that_makes_a_view_or_a_macro_is_refused(made):
    """A later statement that uses it would not show what it reads."""
    con = duckdb.connect()
    con.execute("CREATE TABLE t (id int)")
    with pytest.raises(duckdb.PermissionException, match="makes a view or a macro"):
        duckdb_module.projected_scans(con, "CREATE " + made)
    assert duckdb_module.projected_scans(con, "CREATE TABLE u AS SELECT * FROM t") == []


def test_what_a_function_is_given_is_one_plain_string_or_name_nothing_or_anything_else():
    names = call_locks._names_in("SELECT f('a', b), G( \"B\".c ), h(), i( /* a */ ), j(1), k(a + 1), l((a)), m('a' 'b'), \u00e9(E'a')\u00a0, n\u00a0('\u00e9')")
    assert dict(names.given) == {"f": "'a'", "g": '"B".c', "h": "", **dict.fromkeys("ijklm\u00e9"), "n": "'\u00e9'"}


@pytest.mark.parametrize("function", ["sum", "histogram"])
def test_what_a_function_is_given_is_read_in_one_pass_however_long_its_names_are(function):
    """In moments, where to try each way to part a name would take seconds at this length, and twice as long for each letter
    more."""
    for given in ("a" * 24 + " * 2", ".".join(["a" * 9] * 3) + " + 1"):
        began = time.monotonic()
        assert dict(call_locks._names_in(f"SELECT {function}({given}) FROM t").given) == {function: None}
        assert time.monotonic() - began < 0.5, given


def test_a_name_in_quotes_given_to_a_function_that_reads_a_query_is_a_string_of_the_statement():
    names = call_locks._names_in("""SELECT * FROM query("FROM ""a"".b"), query_table(c."d.e"), f("d e"), query_table('g')""")
    assert names.strings == ("g", 'FROM "a".b', "c.d.e") and not names.worked_out
    assert call_locks._names_in("SELECT * FROM query()").worked_out


def test_the_keyword_default_is_told_from_a_name_in_quotes_and_from_a_string():
    for text in ("INSERT INTO t VALUES (DEFAULT)", "insert into t values (1, default)", "INSERT INTO t VALUES (1, DEFAULT\u00a0)", "INSERT INTO t VALUES (/* a */DEFAULT-- b\n)"):
        assert call_locks._names_in(text).says_default, text
    for text in ("INSERT INTO \"default\" (\"DEFAULT\") VALUES ('default')", "INSERT INTO t VALUES (defaults) -- DEFAULT\n", "INSERT INTO t VALUES ($$DEFAULT$$)"):
        assert not call_locks._names_in(text).says_default, text


@pytest.mark.parametrize(("given", "worked_out"), [
    ("'app.t'", False), ("'FROM app.t'", False), ("app.t", False), ('"App"."t"', False), ('"App" . "t"', True), (" 'it''s' ", False), ("'t', id", False),
    ("'app' || '.t'", True), ("current_setting('a')", True), ("getvariable('a')", True), ("['app.t']", True), ("E'app.t'", True),
    ("$$app.t$$", True), ("'t' /* and */ || 'u'", True), ("(SELECT 't')", True), ("'t'::VARCHAR", True),
    ("'FROM query_table(getvariable(''a''))'", True), ("'FROM \"Query\"(now()::VARCHAR)'", True)])
@pytest.mark.parametrize("function", sorted(pg_locks.READS_BY_STRING))
def test_what_a_function_is_given_for_a_tables_name_is_the_same_everywhere_only_as_a_plain_string_or_a_name(
        function, given, worked_out):
    text, locks = f'SELECT * FROM t, "{function.upper()}" ({given})', _locks()
    names = call_locks._names_in(text)
    assert names.by_string and names.worked_out is worked_out
    if worked_out:  # it is planned once more as it is sent, and may then be another
        with pytest.raises(duckdb.PermissionException, match="worked out as it is planned"):
            locks.naming(_Reach(), text, listed=True)
    else:
        assert locks.naming(_Reach(), text, listed=True).hidden


def _macros_over(con, functions) -> set[str]:
    """DuckDB's own macros whose definition calls one of `functions`, or one of those that does, to the last."""
    written = {name: set(re.findall(r'"?(\w+)"?\s*\(', definition)) for name, definition in con.execute(
        "SELECT function_name, string_agg(macro_definition, ' ') FROM duckdb_functions() WHERE internal AND "
        "function_type IN ('macro', 'table_macro') GROUP BY ALL").fetchall()}
    found: set[str] = set()
    while more := {name for name, calls in written.items() if calls & (set(functions) | found)} - found:
        found |= more
    return found


def test_every_macro_of_duckdbs_over_a_function_that_takes_a_query_or_a_tables_name_as_text_is_listed():
    """`histogram` and `histogram_values`, over `query_table`."""
    con = duckdb.connect()
    over = _macros_over(con, pg_locks.READS_BY_STRING)
    assert over == {"histogram", "histogram_values"} and over <= pg_locks.READS_BY_STRING


def test_every_function_that_reads_a_table_given_by_its_name_is_listed():
    """Over DuckDB's own list of those a FROM clause can call, with the scanners an adapter loads."""
    con = duckdb.connect()
    for scanner in ("postgres", "sqlite"):
        duckdb_module.load_extension(con, scanner, local_only=False)
    con.execute("CREATE TABLE a_table (id int)")
    functions, reading = [name for (name,) in con.execute(
        "SELECT DISTINCT function_name FROM duckdb_functions() WHERE internal AND function_type IN ('table', "
        "'table_macro')").fetchall()], set()
    for name in functions:
        for given in ("'a_table'", "'memory.main.a_table'", "a_table", "['a_table']", "'a_table', 'a_table'", "'FROM a_table'",
                      "a_table, id"):
            try:
                plan = str(con.execute(f'EXPLAIN (FORMAT JSON) SELECT * FROM "{name}"({given})').fetchall())
            except duckdb.Error:
                continue
            if "memory.main.a_table" in plan:
                reading.add(name)
    assert {"query", "query_table", "histogram"} <= reading <= pg_locks.READS_BY_STRING and len(functions) > 100


HOME, AWAY, APART = ("src", "app"), ("memory", "main"), ("src", "elsewhere")
T, OTHER, U = ("src", "app", "t"), ("src", "other", "t"), ("src", "app", "u")


class _Planned:
    """A call's cursor on a database of DuckDB's alone, for the last word on its locks: `tables` stand for those of its
    record of the sources, `then` is where its names are looked up after `lookup`, and `made` what the DuckDB database holds
    of its own. Each source says that it has the tables, the types and the schemas of the record, or, given `live`, those."""

    def __init__(self, tables, beside, lookup, then: str = "", made: str = "", live=None) -> None:
        self.live = live
        self.con = duckdb.connect(config={"python_enable_replacements": False})
        for catalog in ("src", "fa", "fb", "sales"):
            self.con.execute(f"ATTACH ':memory:' AS {catalog}")
        for catalog, schema, table in tables:
            self.con.execute(f'CREATE SCHEMA IF NOT EXISTS {catalog}."{schema}"; CREATE TABLE IF NOT EXISTS {catalog}."{schema}".'
                             f'"{table}" (id int, n int{f', "{table}" int, c varchar' if table not in beside else ''})')  # one named as its table among them
        self.con.execute(f"CREATE SCHEMA IF NOT EXISTS {'.'.join(lookup)}; {made}; USE {'.'.join(lookup)}")
        if then:
            self.con.execute(f"SET search_path = '{'.'.join(lookup)},{then}'")

    @contextlib.contextmanager
    def bounded(self, _catalog):
        yield

    def execute(self, sql, *args):
        if (asked := re.match(r"SELECT \* FROM postgres_query\('(\w+)', ", sql)) is None:
            return self.con.execute(sql, *args)
        if "pg_constraint" in sql:
            return types.SimpleNamespace(fetchall=list)
        catalog, live = asked[1], self.live
        if live is None:
            live = [("relation", *of) for of in self._says("duckdb_tables", "table_name")]
            live += [("type", *of) for of in self._says("duckdb_types", "type_name")]
        rows = {(what, *of) for what, cat, *of in live if cat == catalog and pg_locks._text(pg_locks.folded(of[1])) in sql}
        rows |= {("schema", schema, "") for _, cat, schema, _ in live if cat == catalog and pg_locks._text(schema) in sql}
        return types.SimpleNamespace(fetchall=lambda: sorted(rows))

    def _says(self, of: str, name: str) -> list[tuple]:
        return self.con.execute(f"SELECT database_name, schema_name, {name} FROM {of}() WHERE NOT internal").fetchall()


def _accounted(text: str, held, left=(), closed=(), scans=("t",), lookup=HOME, then="", later=False, own="",
               beside=(), live=None) -> list[str]:
    """What `_Locks.account` makes of the statement `text`, twice, `held` its locks, and `left` and `closed` the relations
    of the scans' names it does not hold, the last in a schema the role may not use: each (catalog, schema, table).
    `beside` are tables of other names, and `own` makes what the DuckDB database holds of its own. `live` is what the
    sources have, where it is not what DuckDB's record of them has."""
    locks, said = _locks(), []
    cursor = _Planned((*held, *left, *closed, *beside), {table for *_, table in beside}, lookup, then, own, live)
    locks._waits.update({"src": 0, "fa": 0, "fb": 0, "sales": 0})
    locks._patient.update(locks._waits)
    locks._sources.made = bool(own)
    locks.statement(duckdb.extract_statements(text)[0].type, later)
    relations: dict = {}
    for catalog, schema, table in (*held, *left, *closed):
        relations.setdefault(catalog, {})[schema, table] = _relation(may_use=(catalog, schema, table) not in closed)
    for catalog, schema, table in held:
        locks._held.setdefault(catalog, set()).add((schema, table))
    locks.naming(cursor, text, listed=True)
    while len(said) < 2:
        try:
            locks.account(cursor, text, {*scans, *locks.unscanned}, relations, {}, ())
            said.append("sent")
        except call_locks._BeginAgain:
            said.append("again")
        except call_locks._CheckAgain:  # with a table its plan did not show, which is then locked as the others are
            assert locks.unscanned <= {table for *_, table in beside}
            for catalog, schema, table in beside:
                locks._held.setdefault(catalog, set()).add((schema, table))
                relations.setdefault(catalog, {})[schema, table] = _relation()
        except duckdb.PermissionException as exc:
            said.append("closed" if "may not use" in str(exc) else "not there" if "has no such table" in str(exc) else "refused")
    return said


WRITES = "INSERT INTO {} SELECT id, n FROM t"
MOOD = "CREATE TYPE src.app.mood AS ENUM ('a')"


@pytest.mark.parametrize(("text", "recorded", "live", "kw"), [
    (WRITES.format("u"), [], [U], {}), (WRITES.format("u"), [U], [], {}),  # made since, and dropped
    (WRITES.format("w"), [U], [("src", "app", "w")], {}), (WRITES.format("u"), [U], [("src", "app", "w")], {}),  # renamed
    (WRITES.format("u"), [U], [("src", "other", "u")], {}), (WRITES.format("other.u"), [U], [("src", "other", "u")], {}),  # moved
    # its name now one of another table: with the catalog alone, and in the second of two schemas it is looked up in
    (WRITES.format("fa.u"), [("fa", "public", "u"), ("fa", "main", "u")], [("fa", "main", "u")], {}),
    (WRITES.format("fa.u"), [("fa", "public", "u"), ("src", "fa", "u")], [("src", "fa", "u")], {}),
    (WRITES.format("u"), [U, ("src", "other", "u")], [("src", "other", "u")], {"then": "src.other"}),
    ("SELECT CAST('a' AS mood) FROM t", [], [("type", "src", "app", "mood")], {}), ("SELECT CAST('a' AS mood) FROM t", [], [], {"own": MOOD})])
def test_a_statement_is_not_sent_where_duckdbs_record_of_what_it_names_is_not_the_sources(text, recorded, live, kw):
    """`recorded` is what DuckDB has a record of beside the table held, and `live` what the source has: the statement is
    planned over what both have, and what DuckDB alone has is there to be found before what is further on."""
    live = [("relation", *T), *(of if len(of) == 4 else ("relation", *of) for of in live)]
    said = _accounted(text, [T], beside=recorded, live=live, **kw)
    assert said in (["not there"] * 2, ["again", "refused"]), said


@pytest.mark.parametrize(("text", "recorded", "kw"), [
    (WRITES.format("u"), [U], {}), (WRITES.format("other.u"), [("src", "other", "u")], {}),
    (WRITES.format("fa.u"), [("fa", "public", "u")], {}), (WRITES.format("fa.u"), [("fa", "main", "u")], {}),
    (WRITES.format("fa.u"), [("fa", "public", "u"), ("fa", "main", "u")], {}), (WRITES.format("u"), [U, ("src", "other", "u")], {"then": "src.other"}),
    (WRITES.format("u"), [("src", "other", "u")], {"then": "src.other"}), ("SELECT CAST('a' AS mood) FROM t", [], {"own": MOOD})])
def test_and_is_where_duckdb_has_a_record_of_what_the_source_has(text, recorded, kw):
    assert _accounted(text, [T], beside=recorded, **kw) == ["sent", "sent"]


STAR = "SELECT * REPLACE ((SELECT max(id) FROM {}) AS id) FROM {}"
UNUSED = {"a WITH clause": ("WITH x AS (SELECT * FROM other.t) SELECT t.* FROM t", ", x"),
          "a materialized one": ("WITH x AS MATERIALIZED (SELECT * FROM other.t) SELECT t.* FROM t", ", x"),
          "a recursive one": ("WITH RECURSIVE x AS (SELECT id FROM t UNION ALL SELECT id FROM other.t) SELECT t.* FROM t", ", x"),
          "a WINDOW clause": ("SELECT * FROM t WINDOW w AS (ORDER BY (SELECT max(id) FROM other.t))", " QUALIFY row_number() OVER w > 0")}


@pytest.mark.parametrize(("text", "kw"), [
    ("SELECT * FROM t", {}), ("SELECT * FROM app.t", {}), ("SELECT * FROM SRC.App.T", {}), ("SELECT count(*) FROM t", {}),
    ("SELECT * FROM t AS a JOIN app.t AS b USING (id)", {"scans": ("t", "t")}), ("SELECT * FROM t WHERE false", {}),
    ("WITH w AS (SELECT * FROM t) SELECT * FROM w JOIN w AS b USING (id)", {"scans": ("t", "t")}), (STAR.format("t", "app.t"), {}),
    # a column named as its table, and an alias spelled as the other schema: `other.t` is a column
    ("SELECT t.t FROM t", {"of": ("src", "t", "t")}), ("SELECT app.t.t FROM app.t", {"of": ("src", "t", "t")}),
    ("SELECT other.t FROM t AS other", {}), ("SELECT other.t FROM t AS a JOIN t AS other USING (id)", {"scans": ("t", "t")}),
    ("INSERT INTO u SELECT other.id, other.t FROM t AS other", {"beside": [U]}),
    ("UPDATE t AS other SET n = other.t WHERE other.t > 1", {}), ("DELETE FROM t AS other WHERE other.t = 1", {}),
    ("MERGE INTO u AS x USING t AS other ON x.id = other.t WHEN MATCHED THEN UPDATE SET n = other.t", {"beside": [U]}),
    ("SELECT a.id FROM t AS a -- other.t", {}), ("DELETE FROM t WHERE c = 'other.t'", {}),
    # a table given as a string, or as a name to a function
    ("SELECT * FROM 't'", {}), ("SELECT * FROM query('FROM app.t')", {}), ("SELECT * FROM query_table('src.app.t')", {}),
    ("SELECT * FROM histogram('t', id)", {}), ("SELECT histogram(id) FROM t", {}),
    # what it reads beside: another table of the source, one whose scan DuckDB took out of the plan, and one of DuckDB's own
    ("SELECT t.id FROM t JOIN u USING (id)", {"scans": ("t", "u"), "held": [T, U]}),
    ("SELECT t.id FROM t, memory.main.t AS own", {"own": "CREATE TABLE memory.main.t (id int)"}),
    # a table it writes to and does not read, and one looked up in the first of several schemas
    ("INSERT INTO u SELECT id, n FROM t", {"beside": [U]}), ("SELECT * FROM t", {"then": "src.other"}),
    # and in the second, where the first has none
    ("SELECT * FROM t", {"lookup": APART, "then": "src.app"}),
    # DuckDB's parser takes one of Unicode's spaces in a string, a comment or a quoted name for no space
    ("UPDATE t SET c = '5 \u20ac \u00a0' -- \u3000", {}),
    # a table named and neither read nor written: DuckDB binds no WITH and no WINDOW clause nothing uses, one it makes is
    # its own, and a function may give a table's columns
    *((unused, {}) for unused, _ in UNUSED.values()), ("CREATE TABLE other.t AS SELECT * FROM t", {}),
    ("CREATE TABLE IF NOT EXISTS other.t AS SELECT * FROM t", {}), ("SELECT * FROM t, pragma_table_info('other.t')", {}),
    # a table of the name both in `public` and in the source's `main`, both held, whichever the catalog alone names
    *((text, {"held": [("src", "public", "t"), ("src", "main", "t")], "lookup": AWAY})
      for text in ("SELECT * FROM src.t", "SELECT * FROM src.main.t", "SELECT * FROM src.public.t")),
    ("SELECT * FROM fa.t", {"held": [("fa", "public", "t")], "of": ("fa", "app", "t"), "lookup": AWAY}),
    # `public`'s, beside one of the name in the source's own schema `main`, which nothing here names
    *((text, {"held": [("src", "public", "t")], "of": ("src", main, "t"), "lookup": lookup}) for main in ("main", "Main") for text, lookup in (
        ("SELECT * FROM t", ("src", "public")), ("SELECT count(*) FROM public.t", ("src", "public")), ("SELECT * FROM src.public.t", AWAY),
        ("SELECT * FROM src.t", ("src", "public")),
        ("SELECT a.id FROM t AS a JOIN public.t AS b USING (id)", ("src", "public"))))])
@pytest.mark.parametrize("may_use", [True, False], ids=["one it may lock", "one of a schema it may not use"])
def test_a_statement_is_sent_where_duckdb_plans_it_over_the_tables_held_alone(text, may_use, kw):
    kw = {"held": [T], **kw}
    other, held = kw.pop("of", OTHER), kw.pop("held")
    assert _accounted(text, held, **{"left" if may_use else "closed": [other]}, **kw) == ["sent", "sent"]


@pytest.mark.parametrize(("text", "held", "kw"), [
    ("SELECT * FROM t", [], {}), ("SELECT * FROM t", [], {"left": [T]}), ("UPDATE t SET id = 1", [], {}),  # nothing is held
    # DuckDB goes on from the schemas a name is looked up in to the source's `main`, and another call can have it find one before
    ("SELECT * FROM t", [("src", "main", "t")], {}), ("SELECT * FROM t", [("src", "main", "t")], {"then": "src.main_of_none", "own": "CREATE SCHEMA src.main_of_none"}),
    ("SELECT * FROM t, src.main.t AS b", [("src", "main", "t")], {}), ("DELETE FROM t", [("src", "main", "t")], {}),
    ("SELECT * FROM t", [OTHER], {"left": [T]}), ("SELECT * FROM other.t", [T], {"left": [OTHER]}),
    ("SELECT * FROM src.t", [OTHER], {"left": [("src", "public", "t")]}), ("SELECT * FROM APP.T", [OTHER], {"left": [T]}),
    ("SELECT * FROM fa.app.t, fb.app.t AS b", [("fa", "app", "t")], {"left": [("fb", "app", "t")], "lookup": AWAY}),
    ("SELECT * FROM t, other /* . */ . t AS b", [T], {"left": [OTHER]}), (STAR.format("other.t", "app.t"), [T], {"left": [OTHER]}),
    ("SELECT * FROM 'other.t', t", [T], {"left": [OTHER]}), ("SELECT * FROM t, query('FROM other.t')", [T], {"left": [OTHER]}),
    ("CREATE TABLE u AS " + STAR.format("other.t", "t"), [T], {"left": [OTHER]}),
    *((unused + used, [T], {"left": [OTHER]}) for unused, used in UNUSED.values()),  # as above, and used once
    # one it writes to, which no plan shows
    *((text, [T], {"left": [OTHER], "beside": [U]}) for text in (
        "INSERT INTO other.t SELECT * FROM t", "INSERT INTO other.t SELECT * FROM app.t WHERE false", "UPDATE other.t SET id = t.id FROM t",
        "DELETE FROM other.t USING t", "MERGE INTO other.t AS a USING t AS b ON a.id = b.id WHEN MATCHED THEN DELETE",
        "INSERT INTO u SELECT id, n FROM t RETURNING (SELECT max(id) FROM other.t)")),
    # one it names whose scan DuckDB takes out of its plan
    ("SELECT id FROM t UNION ALL SELECT id FROM other.t WHERE false", [T], {"left": [OTHER]}),
    # one of the first of two schemas names are looked up in
    ("SELECT * FROM t", [OTHER], {"left": [T], "then": "src.other"}),
    # what an empty database cannot plan, or gives no plan of
    ("EXECUTE t", [T], {"left": [OTHER]}), ("SELECT * FROM t, a_function_no_one_knows('t')", [T], {"left": [OTHER]}),
    ("COPY (SELECT * FROM t) TO 'a_file.csv'", [T], {"left": [OTHER]}), ("SELECT * FROM t, read_csv('a_file.csv')", [T], {"left": [OTHER]}),
    ("FROM (PIVOT t ON c USING count(*))", [T], {"left": [OTHER]}),
    # two whose names differ in case alone, of which DuckDB keeps one, and `public`'s beside one of the source's `main`
    ("SELECT * FROM t, other.t AS b", [T, ("src", "other", "T")], {"left": [("src", "app", "T")], "scans": ("t", "T")}),
    ("SELECT * FROM app.t", [T], {"left": [("src", "APP", "t")]}),
    ("SELECT * FROM src.t", [("src", "main", "t")], {"left": [("src", "public", "t")], "lookup": AWAY}),
    ("SELECT * FROM src.t", [("src", "public", "t")], {"left": [("src", "main", "t")], "lookup": AWAY}),
    ("SELECT * FROM src.t", [("src", "public", "t")], {"left": [("src", "Main", "t")], "lookup": AWAY}),
    ("SELECT * FROM main.t", [("src", "public", "t")], {"left": [("src", "main", "t")], "lookup": ("src", "public")}),
    # nor does DuckDB tell a schema `PUBLIC` from `public`
    ("SELECT * FROM t", [("src", "public", "t")], {"left": [("src", "PUBLIC", "t")], "lookup": ("src", "public")}),
    # a name one that is not held has, which without it would be found further on: in the source's `main`, in the catalog
    # called as its schema, or among DuckDB's own views; and one no table of the source has
    ("SELECT * FROM t", [("src", "main", "t")], {"left": [T]}),
    ("SELECT * FROM sales.t", [("sales", "public", "t")], {"left": [("src", "sales", "t")]}),
    ("SELECT * FROM t, app.t AS b", [T], {"left": [OTHER], "lookup": APART}),
    ("SELECT * FROM sqlite_master, app.sqlite_master AS b", [("src", "app", "sqlite_master")],
     {"left": [("src", "other", "sqlite_master")], "scans": ("sqlite_master",), "lookup": APART}),
    # what its plan scans, and the plan over the tables held does not
    ("SELECT * FROM t", [T, U], {"left": [OTHER], "scans": ("t", "u")})])
def test_a_statement_not_shown_to_need_the_tables_held_alone_is_locked_once_more_whole_and_then_refused(text, held, kw):
    if not (left := kw.get("left")):  # there is none to be locked: it is of a name no table of the source has
        assert _accounted(text, held, **kw) == ["not there", "not there"]
        return
    assert _accounted(text, held, **kw) == ["again", "refused"]
    assert _accounted(text, held, later=True, **kw) == ["refused", "refused"]
    # Nothing the role may do locks one of a schema it may not use, so none is asked again.
    assert _accounted(text, held, closed=left, **{**kw, "left": ()}) == ["closed", "closed"]


def test_what_duckdb_says_of_a_statement_that_does_not_plan_over_the_tables_held_is_logged(caplog):
    with caplog.at_level("INFO", "mnemiq.adapters.call_locks"):
        assert _accounted("SELECT * FROM gone", [T], scans=("gone",)) == ["not there"] * 2
    assert "Table with name gone does not exist" in caplog.text


@pytest.mark.parametrize("held", [(), ("main", "Main")], ids=["neither held", "both held"])
@pytest.mark.parametrize(("text", "lookup"), [("SELECT * FROM t", ("src", "public")), ("SELECT * FROM src.public.t", AWAY)])
def test_a_read_of_publics_table_is_sent_beside_two_schemas_called_main_but_for_their_case(text, lookup, held):
    mains = {"held" if held else "left": [("src", schema, "t") for schema in ("main", "Main")]}
    assert _accounted(text, [("src", "public", "t"), *mains.pop("held", ())], **mains, lookup=lookup) == ["sent", "sent"]


def _over(text: str, *tables, path="src.app", taken=()):
    return call_locks._scanned(text, {table: {"id": "INTEGER", "c": "VARCHAR"} for table in tables}, taken, path)


@pytest.mark.parametrize("text", [
    "SELECT * FROM t", "SELECT count(*) FROM t", "SELECT 1 FROM t WHERE false", "SELECT * FROM t WHERE id IN (SELECT id FROM t WHERE 1 = 2)",
    "SELECT id FROM (SELECT id, (SELECT max(id) FROM t) AS m FROM (SELECT 1 AS id))", "INSERT INTO w SELECT id, c FROM t LIMIT 0"])
def test_a_table_a_statement_reads_is_in_the_plan_over_empty_tables_whatever_the_optimizer_would_take_out(text):
    assert _over(text, T, ("src", "app", "w")) == {T}


@pytest.mark.parametrize("table", [
    ("src", 'Quoted "s', "t"), ("src", "a.b", "c d"), ("a", "a", "b.c d"), ("src", "line\nbreak", "Select"), ("Src", "Ünï", 'two\n"lines"\n'),
    ("src", "public", "public.t")])
def test_a_table_is_told_in_the_plan_over_empty_tables_whatever_its_names_hold(table):
    assert _over("SELECT * FROM " + ".".join('"' + name.replace('"', '""') + '"' for name in table), table) == {table}


@pytest.mark.parametrize(("one", "two"), [("\u00e9", "\u00c9"), ("\u00df", "ss"), ("\u0131", "i")])
def test_two_tables_duckdb_tells_apart_by_the_case_of_a_letter_other_than_a_to_z_are_two_over_empty_tables(one, two):
    first, second = ("src", "app", one), ("src", "app", two)
    assert _over(f'SELECT * FROM "{one}"', first, second) == {first} and _over(f'SELECT * FROM "{two}"', first, second) == {second}
    assert _over(f'SELECT * FROM "{two}"', second, taken=[first]) == {second}


@pytest.mark.parametrize(("text", "path"), [
    ("SELECT id FROM src.app.t WHERE c::src.mood = 'a'", "lite.main"), ("SELECT id FROM t WHERE c::src.Public.MOOD = 'a'", "src.app"),
    ("SELECT id, ROW(1)::pair AS v FROM t", "src.app"), ('CREATE TABLE src."Else Where".made AS SELECT id FROM t', "src.app")])
def test_a_type_and_a_schema_a_statement_names_are_there_over_empty_tables(text, path):
    of = {T: {"id": "INTEGER", "c": "VARCHAR"}}
    kinds = {("src", "public", "mood"): "ENUM('a', 'it''s')", ("src", "app", "Pair"): "STRUCT(x DECIMAL(2,5))",
             ("src", "public", "date"): "ENUM('a')"}  # the last called as one of DuckDB's own
    assert call_locks._scanned(text, of, (), path, {}, kinds, [("src", "else where")]) == {T}
    with pytest.raises(duckdb.CatalogException):
        call_locks._scanned(text, of, (), path)


def test_of_two_tables_whose_names_differ_in_case_alone_either_is_both_over_empty_tables():
    """Whichever of the two DuckDB reads, each has its own columns there, and is given."""
    one, two = ("src", "app", "t"), ("src", "App", "T")
    tables = {one: {"id": "INTEGER", "Only One": "DATE"}, two: {"ID": "INTEGER", "only_two": "VARCHAR"}}
    for text in ('SELECT id, "Only One", only_two FROM t', "SELECT COLUMNS('^O') FROM app.\"T\""):
        assert call_locks._scanned(text, tables, (), "src.app") == {one, two}
    with pytest.raises(duckdb.CatalogException):  # one that may not be read is either too
        call_locks._scanned("SELECT id FROM t", {one: tables[one]}, [two], "src.app")


@pytest.mark.parametrize(("public", "main"), [("public", "main"), ("PUBLIC", "main"), ("public", "Main")])
def test_a_table_written_with_its_catalog_alone_is_the_one_of_public_or_of_both(public, main):
    """PostgreSQL's schema by default is `public`, and an empty database's `main`."""
    one, two = ("src", public, "t"), ("src", main, "t")
    assert _over("SELECT * FROM src.t", one, path="memory.main") == {one} == _over("SELECT * FROM src.public.t", one, path="memory.main")
    assert _over("SELECT * FROM src.t", one, two, path="memory.main") == {two}  # over the source, `one`: both are given
    assert _over("SELECT * FROM src.public.t, src.main.t AS b", one, two, path="memory.main") == {one, two}


@pytest.mark.parametrize("text", [
    "SELECT * FROM read_csv('{file}')", "SELECT * FROM '{file}'", "SELECT * FROM read_text('{file}')", "SELECT * FROM glob('{file}')",
    "SELECT * FROM query('FROM read_csv(''{file}'')')", "COPY (SELECT 1 AS id) TO '{made}'", "COPY t FROM '{file}'",
    "ATTACH '{made}' AS another", "SELECT * FROM read_csv('https://127.0.0.1:9/a.csv')", "SELECT * FROM postgres_scan('host=127.0.0.1 port=9', 'public', 't')", "SELECT * FROM postgres_query('src', 'SELECT 1')",
    "SELECT * FROM sqlite_scan('{file}', 't')"])
def test_a_statement_planned_over_empty_tables_reaches_no_file_and_no_server(text, tmp_path):
    file, made = tmp_path / "there.csv", tmp_path / "made"
    file.write_text("id\n1\n")
    with pytest.raises(duckdb.Error):
        _over(text.format(file=file, made=made), T)
    assert not made.exists()


def test_what_a_statement_selects_and_filters_by_is_not_worked_out_as_it_is_planned_over_empty_tables():
    """DuckDB's optimizer would work out a value there that is the same for every row, however long that takes: no interrupt
    stops it as it plans."""
    with contextlib.closing(connect_duckdb(local_only=True)) as con, contextlib.closing(call_locks._opened(())) as opened:
        for sql in ("SELECT 20 + 22", "SELECT 1 FROM range(3) t(i) WHERE i < 20 + 22",
                    "SELECT 1 FROM range(3) t(i) JOIN range(4) u(j) ON i = j AND j < 20 + 22"):
            assert "42" in str(con.execute(f"EXPLAIN (FORMAT JSON) {sql}").fetchall()), sql
            assert "42" not in str(opened.execute(f"EXPLAIN (FORMAT JSON) {sql}").fetchall()), sql


# The tables DuckDB's plan of a statement scans, planned over empty ones: in a process of its own (`_ended_or_said`).
_OVER_EMPTY_TABLES = """
import sys
from mnemiq.adapters import call_locks
columns = {"id": "INTEGER", "t": "INTEGER"}
tables = {("src", "public", name): columns for name in ("a", "b")}
print(sorted(name for *_, name in call_locks._scanned(sys.argv[1], tables, (), "src.public")))
"""


def _ended_or_said(code: str, *given: str) -> str:
    """What a process of its own says that runs `code`, or how it ended."""
    ran = subprocess.run([sys.executable, "-c", code, *given], capture_output=True, text=True, timeout=120)
    return ran.stdout.strip() if ran.returncode == 0 else f"ended with {ran.returncode}: {ran.stderr[-300:]}"


@pytest.mark.parametrize("sql", [
    "SELECT x.id FROM a x ASOF JOIN b ON x.id = b.id AND x.t >= b.t",
    "SELECT x.id FROM (SELECT * FROM a) x ASOF JOIN b ON x.id = b.id AND x.t >= b.t",
    "WITH x AS (SELECT * FROM a) SELECT x.id FROM x ASOF LEFT JOIN b ON x.t >= b.t",
    "SELECT x.id FROM a x ASOF JOIN b ON x.id <> b.id AND x.t >= b.t",
    "INSERT INTO a SELECT x.id, b.t FROM a y JOIN a x ON x.id = y.id ASOF JOIN b ON x.t >= b.t",
    "MERGE INTO a USING b ON a.id = b.id WHEN NOT MATCHED BY SOURCE THEN DELETE",
    "MERGE INTO a USING b ON a.id = b.id WHEN MATCHED THEN DELETE WHEN NOT MATCHED BY SOURCE THEN UPDATE SET t = 0"])
def test_a_statement_duckdb_plans_with_its_optimizer_alone_is_planned_over_empty_tables(sql):
    """DuckDB 1.5.4 cannot plan every ASOF JOIN, nor a MERGE with a WHEN NOT MATCHED BY SOURCE, with its optimizer off."""
    assert _ended_or_said(_OVER_EMPTY_TABLES, sql) == "['a', 'b']"


def test_an_asof_join_as_it_is_written_plans_in_a_database_statements_are_planned_in():
    """None is planned so there: a second net beneath `_without_asof`."""
    assert _ended_or_said("""
import sys
from mnemiq.adapters import call_locks
con = call_locks._opened(())
con.execute("CREATE TABLE a (id INTEGER, t INTEGER); CREATE TABLE b (id INTEGER, t INTEGER)")
print(len(con.execute("EXPLAIN " + sys.argv[1]).fetchall()) > 0)
""", "SELECT x.id FROM (SELECT * FROM a) x ASOF JOIN b ON x.id = b.id AND x.t >= b.t") == "True"


@pytest.mark.parametrize(("sql", "planned"), [
    ("SELECT x.id FROM a x ASOF JOIN b ON x.t >= b.t", ["SELECT x.id FROM a x  JOIN b ON x.t >= b.t"]),
    ("SELECT x.id FROM a x JOIN b ON x.t >= b.t", ["SELECT x.id FROM a x JOIN b ON x.t >= b.t"]),
    ("SELECT x.id FROM a x JOIN b ON 'q' = 'q'::asof LEFT JOIN b c ON true", [
        "SELECT x.id FROM a x JOIN b ON 'q' = 'q':: LEFT JOIN b c ON true",
        "SELECT x.id FROM a x JOIN b ON 'q' = 'q'::asof LEFT JOIN b c ON true"])],
    ids=["as a plain one", "no ASOF JOIN", "a type called so, as written"])
def test_an_asof_join_is_planned_over_empty_tables_as_a_plain_one(monkeypatch, sql, planned):
    """Which names the same tables; and where DuckDB reads no such join in it, as written too."""
    looks, seen = call_locks._Looks(), []

    class Told:
        def __init__(self, con) -> None:
            self.con = con

        def execute(self, sent: str, *given):
            seen.extend(sent.removeprefix("EXPLAIN (FORMAT JSON) ") for _ in range(sent.startswith("EXPLAIN")))
            return self.con.execute(sent, *given)

    @contextlib.contextmanager
    def one(tables):
        with looks.one(tables) as con:
            yield Told(con)

    monkeypatch.setattr(call_locks, "_LOOKS", types.SimpleNamespace(one=one))
    tables = {("src", "public", name): {"id": "INTEGER", "t": "INTEGER"} for name in ("a", "b")}
    types_there = {("src", "public", "asof"): "ENUM('q')"}
    assert call_locks._scanned(sql, tables, (), "src.public", types=types_there) == set(tables) and seen == planned
    seen.clear()
    with pytest.raises(duckdb.CatalogException, match="Table with name b does not exist"):
        call_locks._scanned(sql, dict(list(tables.items())[:1]), (), "src.public", types=types_there)
    assert seen == planned  # each text once


@pytest.mark.parametrize("sql", [
    "SELECT COLUMNS('ASOF') FROM (SELECT EXISTS (FROM a x ASOF JOIN b USING (id)))",
    "INSERT INTO a (id) SELECT COLUMNS('ASOF')::INTEGER FROM (SELECT EXISTS (FROM a x ASOF JOIN b USING (id)))"])
def test_an_asof_join_is_planned_over_empty_tables_in_no_other_way(sql):
    """A statement that reads a column by the name DuckDB makes of the join's text does not plan as a plain one."""
    tables = {("src", "public", name): {"id": "INTEGER", "t": "INTEGER"} for name in ("a", "b")}
    with pytest.raises(duckdb.BinderException, match="No matching columns found"):
        call_locks._scanned(sql, tables, (), "src.public")


@pytest.mark.parametrize("ran_out", [0, 1])
def test_a_call_whose_time_has_run_out_plans_its_statement_over_empty_tables_no_more(monkeypatch, ran_out):
    """Planning stops for no interrupt, so each of the two tries asks first."""
    clock, planned = [0.0], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    locks = _locks(deadline=ran_out)

    def scanned(*of):
        planned.append(clock[0])
        clock[0] += 1
        raise duckdb.BinderException("it does not plan there")
    monkeypatch.setattr(call_locks, "_scanned", scanned)
    monkeypatch.setattr(call_locks, "_recorded_types", lambda *of: {"id": "INTEGER"})
    cursor = _Planned([T], (), HOME)
    locks.statement(duckdb.StatementType.SELECT, False)
    locks.naming(cursor, "SELECT * FROM t", listed=True)
    with pytest.raises(duckdb.InterruptException):
        locks._shown(cursor, "SELECT * FROM t", {("t",)}, {T}, set(), ())
    assert planned == [0.0] * ran_out


# ---- the databases of DuckDB's own a statement is planned in ------------------------------------------------------------


def test_duckdb_finds_something_of_its_own_by_names_enough():
    assert len(forms.OWN_NAMES) > 30 and {"duckdb_tables", "pg_class", "sqlite_master"} <= set(forms.OWN_NAMES)
    assert call_locks._own_names() == set(forms.OWN_NAMES)


@pytest.mark.parametrize("form", [*forms.SPELLINGS.values(), 'INSERT INTO {t} (id) SELECT count(*) FROM "{n}"'], ids=[*forms.SPELLINGS, "a write"])
def test_a_name_no_table_held_has_is_refused_however_it_is_written(tmp_path, monkeypatch, form):
    """Through what a call goes by, over the names DuckDB, or a file, would else answer for."""
    monkeypatch.chdir(tmp_path)
    forms.make_files()
    for name in (*forms.OWN_NAMES, *forms.FILES, "no_table"):
        text = forms.spelled(form, name, "t")
        assert _accounted(text, [T], scans=("t",) if " t" in text else ()) == ["not there"] * 2, name


@pytest.mark.parametrize("held", [("src", "app"), ("src", "public"), ("src", "main")], ids=lambda of: of[1])
def test_a_table_held_under_a_name_of_duckdbs_own_is_read_and_no_other_of_those_names_beside_it(held):
    others = dict(zip(forms.OWN_NAMES, [*forms.OWN_NAMES[1:], forms.OWN_NAMES[0]], strict=True))
    for name in forms.OWN_NAMES:
        table = (*held, name)
        assert _accounted(f'SELECT * FROM src.{held[1]}."{name}"', [table], scans=(name,)) == ["sent", "sent"], name
        alone = _accounted(f'SELECT * FROM "{name}"', [table], scans=(name,))
        assert alone == (["sent", "sent"] if held[1] == "app" else ["not there"] * 2), name
        both = f'SELECT * FROM src.{held[1]}."{name}", "{others[name]}"'
        assert _accounted(both, [table], scans=(name,)) == ["not there"] * 2, name


@pytest.mark.parametrize("text", ["SELECT * FROM t WHERE false", "SELECT * FROM t LIMIT 0", "SELECT 1 FROM t LEFT JOIN u ON false",
                                  "SELECT id FROM t WHERE id IN (SELECT id FROM u WHERE 1 = 2)"])
def test_a_table_duckdb_takes_out_of_its_plan_is_locked_before_the_statement_is_sent(text):
    """What it reads shows in the plan as it is before it is optimized: DuckDB plans the statement anew as it is sent."""
    beside = [T, ("src", "app", "u")]
    locks, cursor = _locks(), _Planned(beside, {"t", "u"}, HOME)
    locks._waits["src"] = 0
    locks._patient.add("src")
    locks.statement(duckdb.StatementType.SELECT, False)
    locks.naming(cursor, text, listed=True)
    with pytest.raises(call_locks._CheckAgain):
        locks.account(cursor, text, (), {"src": {}}, {}, ())
    assert locks.unscanned == {table for *_, table in beside if f" {table}" in text}


class _Keyed:
    """A cursor's stand-in for a source with one table, `src.app.k`: its columns, by their types, as DuckDB's record has
    them, and its keys, by their columns, as the source says."""

    def __init__(self, columns: dict[str, str], keys: list[tuple[str, list[str]]]) -> None:
        self.said = {pg_locks.keys_statement([("app", "k")]): [("app", "k", f"key_{i}", kind == "PRIMARY KEY", column)
                                                               for i, (kind, of) in enumerate(keys) for column in of]}
        self.columns = list(columns.items())

    @contextlib.contextmanager
    def bounded(self, _catalog):
        yield

    def execute(self, sql, *args):
        if sql == call_locks._SURROUNDINGS:
            rows = [("src", "app", "src.app")]
        elif "postgres_query(" in sql:
            rows = next((rows for statement, rows in self.said.items() if statement in sql), [("relation", "app", "k")])
        else:
            rows = self.columns
        return types.SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: rows[0])


ONE, TWO, OTHER_ONE = ("PRIMARY KEY", ["id"]), ("PRIMARY KEY", ["c", "id"]), ("UNIQUE", ["c"])


@pytest.mark.parametrize(("keys", "targets"), [
    ([ONE], ["", "(id)", '("ID")']), ([TWO], ["(id, c)", "(c, id)"]), ([OTHER_ONE], ["", "(c)"]), ([ONE, OTHER_ONE], ["(id)", "(c)"])],
    ids=["one", "of two columns", "a unique one", "both"])
@pytest.mark.parametrize("kind", ["INTEGER", "UUID", "INTERVAL", "INTEGER[]", "INTEGER[2]", "STRUCT(a INTEGER, b VARCHAR)", "MAP(INTEGER, VARCHAR)",
                                  "UNION(a INTEGER)", "ENUM('a', 'b')", "JSON"])
def test_an_insert_that_says_what_to_do_about_a_row_that_is_there_is_planned_with_the_keys_of_duckdbs_record(kind, keys, targets):
    """Of whatever type: a column of one a table of DuckDB's own has no key of is text there. Without the keys it does not
    plan."""
    def shown(text: str, keys: list) -> bool:
        locks, cursor = _locks(), _Keyed({"id": kind, "c": "VARCHAR", "n": "INTERVAL"}, keys)
        locks._waits["src"] = 0
        locks._patient.add("src")
        locks.statement(duckdb.StatementType.INSERT, False)
        locks.naming(cursor, text, listed=True)
        return locks._shown(cursor, text, {("k",)}, {("src", "app", "k")}, set(), ())

    for target in targets:
        for then in ("DO NOTHING", *(["DO UPDATE SET n = excluded.n + INTERVAL 1 DAY"] if target else ())):
            text = f"INSERT INTO k SELECT * FROM k ON CONFLICT {target} {then}"
            assert shown(text, keys) and not shown(text, []), text
    assert shown("INSERT INTO k SELECT id, c, n + INTERVAL 1 DAY FROM k", keys)


class _Told:
    """A database for a look, telling what is run on it and closed."""

    def __init__(self, con, fails_at: int | None = None, error=duckdb.OutOfMemoryException) -> None:
        self.con, self.fails_at, self.error, self.run, self.closed = con, fails_at, error, 0, False

    def execute(self, sql, *args):
        self.run += 1
        if self.run - 1 == self.fails_at:
            raise self.error("it fails")
        return self.con.execute(sql, *args)

    def close(self) -> None:
        self.closed = True
        self.con.close()


@pytest.fixture
def looks(monkeypatch):
    """The databases opened for the looks of a test, and none kept from before it."""
    opened, real, own = [], call_locks._opened, call_locks._Looks()
    monkeypatch.setattr(call_locks, "_LOOKS", own)
    monkeypatch.setattr(call_locks, "_opened", lambda names: opened.append(_Told(real(names))) or opened[-1])
    return opened


def _state(con) -> list:
    """Whatever a statement planned on `con` could leave there."""
    return [con.execute(sql).fetchall() for sql in (
        "SELECT database_name, path, readonly FROM duckdb_databases() ORDER BY ALL", "SELECT name, value FROM duckdb_settings() ORDER BY ALL",
        "SELECT database_name, schema_name FROM duckdb_schemas() ORDER BY ALL", "SELECT database_name, schema_name, table_name FROM duckdb_tables() ORDER BY ALL",
        "SELECT database_name, schema_name, view_name, sql FROM duckdb_views() ORDER BY ALL", "SELECT count(*) FROM duckdb_functions()",
        "SELECT current_catalog(), current_schema(), current_setting('search_path')", "SELECT count(*) FROM duckdb_prepared_statements()",
        "SELECT count(*) FROM duckdb_sequences()", "SELECT count(*) FROM duckdb_types()")]


LEAVES = ["SELECT * FROM t", "SELECT * FROM no_table", "SELECT * FROM taken", "SELECT 1 +", "SELECT nothing FROM t", "CREATE TABLE x AS SELECT * FROM t",
          "CREATE TEMP TABLE x AS SELECT 1", "CREATE VIEW x AS SELECT 1", "CREATE TEMP MACRO x() AS 1", "CREATE SCHEMA x", "CREATE SEQUENCE x",
          "CREATE TYPE x AS ENUM ('a')", "DROP TABLE t", "ALTER TABLE t ADD COLUMN x int", "INSERT INTO t (id) VALUES (1)", "UPDATE t SET id = 1",
          "DELETE FROM t", "SET threads = 2", "SET VARIABLE x = 1", "SET search_path = 'temp'", "RESET threads", "PREPARE x AS SELECT * FROM t",
          "BEGIN", "BEGIN; CREATE TABLE y (id int)", "SELECT 1; CREATE TABLE z (id int)", "CREATE SECRET x (TYPE s3)", "PRAGMA enable_profiling", "LOAD json",
          "CALL pragma_version()", "VACUUM", "CHECKPOINT", "COPY t TO 'a_file.csv'", "ATTACH ':memory:' AS x", "USE memory", "DETACH src"]


def test_a_look_leaves_nothing_for_the_next(looks, tmp_path, monkeypatch):
    """One database is kept and used for each, whatever is planned there and whether it plans, and it is then as it was
    opened; the same names are other tables in the next."""
    monkeypatch.chdir(tmp_path)
    _over("SELECT * FROM t", T)
    before = _state(looks[0].con)
    for text in LEAVES:
        with contextlib.suppress(duckdb.Error):
            _over(text, T, ("src", "app", "two"), taken=[("src", "app", "taken")])
        assert _state(looks[0].con) == before, text
        assert _over("SELECT * FROM t", OTHER, path="src.other") == {OTHER}, text
    assert len(looks) == 1 and not looks[0].closed and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error", [duckdb.OutOfMemoryException, duckdb.InterruptException, RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("fails_at", range(5), ids=["as its schemas are made", "as a type is", "as its tables are", "as it is planned", "as they are taken away"])
def test_a_database_a_look_fails_in_is_closed_and_the_next_look_has_another(looks, fails_at, error):
    assert _over("SELECT * FROM t", T) == {T}
    looks[0].run, looks[0].fails_at, looks[0].error = 0, fails_at, error
    planning = fails_at == 3 and issubclass(error, duckdb.Error)
    with pytest.raises(error):
        call_locks._scanned("SELECT * FROM t", {T: {"id": "INTEGER"}}, (), "src.app", types={("src", "app", "mood"): "ENUM('a')"})
    assert looks[0].closed is not planning  # one whose statement does not plan is as it was, its tables taken away
    assert _over("SELECT * FROM t", OTHER, path="src.other") == {OTHER} and len(looks) == (1 if planning else 2)


def test_no_look_waits_for_another_and_few_databases_are_kept(looks):
    """More looks at once than are kept, each on a database of its own; those over the number are closed after."""
    at_once = call_locks._Looks.KEPT + 3
    everyone, found = threading.Barrier(at_once, timeout=20), []
    real = call_locks._LOOKS

    @contextlib.contextmanager
    def one(tables):
        with real.one(tables) as con:
            everyone.wait()  # which none passes before each has its own
            yield con

    call_locks._LOOKS = types.SimpleNamespace(one=one)
    try:
        for _ in range(2):
            threads = [threading.Thread(target=lambda: found.append(_over("SELECT * FROM t", T))) for _ in range(at_once)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
    finally:
        call_locks._LOOKS = real
    assert found == [{T}] * at_once * 2
    assert len(looks) == 2 * at_once - call_locks._Looks.KEPT and sum(not of.closed for of in looks) == call_locks._Looks.KEPT == 4


def test_a_table_under_a_name_of_duckdbs_own_has_a_database_that_is_not_kept(looks):
    of = ("src", "app", "duckdb_tables")
    assert _over("SELECT * FROM t", T) == {T}
    assert _over("SELECT * FROM duckdb_tables", of) == {of}
    assert [told.closed for told in looks] == [False, True]
    with pytest.raises(duckdb.CatalogException):
        _over("SELECT * FROM duckdb_tables", T)
    assert len(looks) == 2


@pytest.mark.parametrize("without", [None, "enable_external_access", "python_enable_replacements"])
def test_a_name_there_is_no_table_of_is_no_variable_of_this_process(monkeypatch, without):
    """DuckDB reads one of the code that calls it by its name, where it may: either setting alone keeps it from that."""
    assert {"enable_external_access", "python_enable_replacements"} <= {name for name, on in call_locks._APART.items() if on is False}
    monkeypatch.setattr(call_locks, "_APART", {name: on for name, on in call_locks._APART.items() if name != without})
    monkeypatch.setattr(call_locks, "_LOOKS", call_locks._Looks())  # none opened as it was before, and none left for others
    monkeypatch.setattr(call_locks, "a_frame", duckdb.sql("SELECT 1 AS id").arrow().read_all(), raising=False)
    with pytest.raises(duckdb.CatalogException):
        _over("SELECT * FROM a_frame", T)


@pytest.mark.parametrize("form", [*forms.FORMS.values(), *forms.WRITES], ids=[*forms.FORMS, "INSERT", "UPDATE", "DELETE"])
def test_a_table_is_found_wherever_duckdbs_grammar_lets_a_statement_read_it(form):
    """Each place an expression, a query or a table may stand, a second table of the name read there: the last look at the
    locks finds it, whatever chose them; and where that one is held too, shows that no third is read."""
    text, first, second = forms.written(form, "", "src"), ("src", "app", "t_case"), ("src", "other", "t_case")
    kw = {"scans": ("t_case", "t_case"), "beside": [("src", "app", name) for name in ("u", "w")]}
    assert _accounted(text, [first], left=[second], **kw) == ["again", "refused"]
    assert _accounted(text, [first], closed=[second], **kw) == ["closed", "closed"]
    assert _accounted(text, [first, second], closed=[("src", "closed", "t_case")], **kw) == ["sent", "sent"]


@pytest.mark.parametrize("form", forms.WITHOUT.values(), ids=forms.WITHOUT)
def test_duckdb_plans_no_statement_where_its_grammar_alone_lets_an_expression_stand(form):
    """Else the place is one a table can be read in, and belongs among `forms.FORMS`."""
    con = duckdb.connect()
    con.execute("CREATE SCHEMA other; CREATE TABLE other.t_case (id int, c varchar); CREATE TABLE t_case (id int, c varchar, "
                "n int); CREATE TABLE w (id int, n int)")
    with pytest.raises(duckdb.Error):
        con.execute("EXPLAIN " + forms.written(form, "", "memory"))


class _Record:
    """A cursor's stand-in for DuckDB's record of a source: the tables it holds, each by its schema's name and its own as
    it is stored."""

    def __init__(self, *tables: tuple[str, str]) -> None:
        self.tables, self.rows = tables, []

    def execute(self, sql, *args):
        if sql == call_locks._RECORDED_SCHEMAS:
            self.rows = [(schema,) for schema in sorted({schema for schema, _ in self.tables})]
        elif any(sql.startswith("DESCRIBE ") and sql.endswith(pg_locks.relation_name(table)) for table in self.tables):
            self.rows = [("id", "INTEGER")]
        else:
            raise duckdb.CatalogException(sql)
        return self

    def fetchall(self) -> list[tuple]:
        return self.rows


@pytest.mark.parametrize("gone", [("public", "t"), ("public", "T")])
@pytest.mark.parametrize("text", ['SELECT * FROM fa.t, fa."T" AS b', 'SELECT * FROM fa.public.t, fa /* . */ . public."T" AS b'])
def test_a_table_duckdbs_record_holds_and_the_source_does_not_is_told_by_its_own_name(text, gone):
    """Of two whose names differ in case alone, both named in the statement and each in another schema too, the one gone;
    and nothing while the source has both."""
    record = [(schema, table) for schema in ("other", "public") for table in ("t", "T")]
    naming, tables = _naming(text, lookup=AWAY), ["T", "t"]
    for left, said in ((set(record), set()), (set(record) - {gone}, {gone})):
        assert _locks()._recorded_alone(_Record(*record), naming, "fa", tables, {}, left, one=True) == said


@pytest.mark.parametrize("text", ["SELECT * FROM t", 'SELECT * FROM "SALES".t', "SELECT * FROM src.Sales.t"])
@pytest.mark.parametrize("gone", ["sales", "SALES"])
def test_a_table_gone_from_one_of_two_schemas_that_differ_in_case_alone_is_told_by_its_schemas_own_name(text, gone):
    record = {("sales", "t"), ("SALES", "t")}
    naming = _naming(text, lookup=("src", "SALES"))
    told = _locks()._recorded_alone(_Record(*record), naming, "src", ["t"], {}, record - {(gone, "t")}, one=True)
    # the one a bare name is of is the one written so, where the source has it
    assert told == ({(gone, "t")} if text != "SELECT * FROM t" or gone == "SALES" else set())


@pytest.mark.parametrize("beside", [(), ("sales",)], ids=["alone", "beside one that differs in case alone"])
@pytest.mark.parametrize("text", ['SELECT * FROM "Sales".t', "SELECT * FROM src.sales.t"])
def test_a_table_gone_from_a_schema_the_text_names_is_told_whatever_the_case_the_schema_is_written_in(text, beside):
    """The one names are looked up in and any other of the source still have theirs."""
    record = {(schema, "t") for schema in ("public", "Sales", *beside)}
    told = _locks()._recorded_alone(_Record(*record), _naming(text, lookup=("src", "public")), "src", ["t"], {}, record - {("Sales", "t")}, one=True)
    assert told == {("Sales", "t")}


def test_what_the_locks_need_of_a_relation_is_read_off_the_end_of_a_facts_row():
    """Only `true` is a grant of SELECT, and only `false` is a schema the role may not use: an answer that is neither
    leaves the relation one LOCK TABLE is not trusted with and one that is not left out."""
    assert [name for name, _ in pg_locks.RELATION_FACTS] == [
        "table_oid", "table_kind", "may_select", "may_use", "has_children", "has_rules"]
    rows = [("app", "t", "c", "facts", 23, 20000, "r", True, False, True, False),
            ("app", "t", "d", "facts", 25, 20000, "r", True, False, True, False),
            ("app", "u", "c", "facts", 23, 20001, "p", None, None, None, None), ("app", "v", "c", "facts", 23, 20002, "r", True, True, False, True)]
    assert pg_projection.relations_of(rows) == {
        ("app", "t"): pg_locks.Relation(20000, "r", may_select=True, may_use=False, has_children=True),
        ("app", "u"): pg_locks.Relation(20001, "p", may_select=False, may_use=True, has_children=False),
        ("app", "v"): pg_locks.Relation(20002, "r", may_select=True, may_use=True, has_children=False, has_rules=True)}
    assert pg_projection.types_of(rows) == {("app", "t", "c"): 23, ("app", "t", "d"): 25, ("app", "u", "c"): 23, ("app", "v", "c"): 23}


def test_a_numerics_digits_are_written_as_the_source_writes_its_type():
    def row(column, modifier, of_an_array=False, kind=1700):
        return ("app", "t", column, None, None, modifier, kind, of_an_array, "a name", None, True, None, None, 1231, 20000)

    modifier = {(10, 2): 655366, (3, -2): 198658, (4, 19): 262167}  # as a PostgreSQL 16 keeps them
    rows = [row("text", 14, kind=1043), row("bare", -1), row("some", -1, of_an_array=True), row("money", modifier[10, 2]),
            row("list", modifier[10, 2], of_an_array=True), row("tens", modifier[3, -2]), row("small", modifier[4, 19])]
    assert pg_projection.digits_of(rows) == {("app", "t", column): f"pg_catalog.numeric{written}" for column, written in {
        "bare": "", "some": "[]", "money": "(10, 2)", "list": "(10, 2)[]", "tens": "(3, -2)", "small": "(4, 19)"}.items()}


@pytest.mark.parametrize("text", ["SELECT * FROM fa.t", "SELECT * FROM query('SELECT * FROM fa.t')"])
def test_a_table_duckdbs_record_alone_has_is_not_taken_for_the_one_found_after_it(text):
    """By its catalog alone a name is of a table of `public` before one of `main`. Where the source has the one of `main`
    alone, that is the one the call holds, and DuckDB, by its record, reads the other."""
    held, live = [("fa", "main", "t")], [("relation", "fa", "main", "t")]
    assert _accounted(text, held, live=live) == ["sent"] * 2
    assert _accounted(text, held, beside=[("fa", "public", "t")], live=live) == ["not there"] * 2


def test_a_table_of_a_name_of_duckdbs_own_is_found_by_its_catalog_alone():
    for name in ("pg_views", "sqlite_master", "duckdb_tables"):
        assert _accounted(f"SELECT * FROM fa.{name}", [("fa", "public", name)], scans=(name,)) == ["sent"] * 2, name


def _refusal(text: str, held=(), **kw) -> str:
    """The words a statement is refused in by the last look."""
    said = []
    account = call_locks._Locks.account

    def kept(self, *args):
        try:
            return account(self, *args)
        except duckdb.PermissionException as exc:
            said.append(str(exc))
            raise

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(call_locks._Locks, "account", kept)
        _accounted(text, held or [T], **kw)
    return said[-1]


def test_a_statement_too_large_to_be_planned_again_is_refused_as_that(monkeypatch):
    monkeypatch.setitem(call_locks._APART, "memory_limit", "8MB")
    monkeypatch.setattr(call_locks, "_LOOKS", call_locks._Looks())
    assert _accounted("INSERT INTO t (c) VALUES ('x')", [T], scans=()) == ["sent"] * 2
    assert "too large to be checked" in _refusal(f"INSERT INTO t (c) VALUES ('{'x' * 20_000_000}')", scans=())


def test_a_name_that_is_not_where_it_is_looked_up_first_is_refused_as_that_beside_a_closed_schema():
    held, closed = [("src", "main", "t")], [("src", "closed", "t")]
    assert "not where such a name is looked up first" in _refusal("SELECT * FROM t", held, closed=closed)


def test_a_table_with_a_column_of_a_type_duckdb_makes_no_table_with_is_refused_as_that(monkeypatch):
    types_of = call_locks._recorded_types
    monkeypatch.setattr(call_locks, "_recorded_types", lambda *args: (
        columns := types_of(*args)) and {**columns, "n": 'STRUCT(x INTEGER, "X" INTEGER)'})
    assert "a composite two of whose fields differ in case alone" in _refusal("SELECT id FROM t")


@pytest.mark.parametrize("text", ["SELECT histogram(id % 3) FROM t", "SELECT histogram(query_id) FROM t",
                                  "SELECT * FROM query('SELECT * FROM ' || 't')"])
def test_a_statement_that_calls_a_function_reading_by_a_string_is_refused_in_words_true_of_it(text):
    names = call_locks._names_in(text)
    assert names.worked_out
    assert "`histogram`" in call_locks._WORKED_OUT and "such a function's name in it" in call_locks._WORKED_OUT


def test_a_call_out_of_time_once_it_began_again_says_all_that_can_have_held_it_up():
    locks = _locks()
    locks._since = 0.0
    said = str(locks.ran_out(duckdb.InterruptException("INTERRUPT Error: Interrupted!")))
    assert "being changed" in said and "locked there" in said and "record of the source was being read again" in said


@pytest.mark.parametrize("plan", [[], [("physical_plan", "[")], [("physical_plan", '[{"name": "S", "extra_info": {"Table": "x"}}]')]])
def test_a_view_whose_plan_cannot_be_read_is_not_taken_for_one_sqlite_reads_whole(plan):
    cursor = types.SimpleNamespace(execute=lambda _sql: types.SimpleNamespace(fetchall=lambda: plan))
    assert call_locks._Locks._given_whole(cursor, ("lite", "main", "v")) is None


# How each transaction of a call that begins again begins, before its setup: DuckDB's optimiser on, whatever the check before
# left it (`mnemiq.adapters.duckdb._unplannable_columns`).
BEGUN = ("BEGIN", "PRAGMA enable_optimizer")


class _Clock:
    """The transaction a call begins again on, recorded, and the clock it goes by."""

    def __init__(self) -> None:
        self.now, self.sql = 100.0, []

    def execute(self, sql, *args):
        self.sql.append(sql)
        return self


def _begin_again(locks, read_anew=lambda: None) -> None:
    """Have the call begin again as `_send` has it: all it holds given back, then the catalogue lock asked for."""
    locks.give_back()
    with duckdb_module._Hold(locks._lock, locks._waiting, exclusive=False) as hold:
        locks.begin_again(hold, read_anew)
        hold.checked()


@pytest.mark.parametrize(("deadline", "wait_s", "waited", "ends"), [
    (103.0, 30.0, 0.0, 103.0), (None, 5.0, 0.0, 105.0), (None, 5.0, 2.0, 103.0)],
    ids=["the call's time", "the statement time limit", "the statement time limit, some of it waited before"])
def test_a_call_begins_again_until_its_time_runs_out_and_is_then_answered_as_the_source_not_answering(
        monkeypatch, deadline, wait_s, waited, ends):
    """However often a lock is not to be had, or what was read is not the source's once it is: each time the transaction
    is rolled back, every lock with it, and begun anew with its setup; past the call's time, or, without one, the
    statement time limit in all, nothing is begun and the call is answered as the source not answering."""
    clock = _Clock()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    locks = _locks(clock, deadline=deadline, wait_s=wait_s, setup=("USE src.public",))
    locks._waiting.waited[0] = waited
    locks._held["src"] = {("public", "t")}
    begun = 0
    with pytest.raises(NoConnectionInTime, match="not sent"):
        for _ in range(100):
            _begin_again(locks)
            begun += 1
            assert clock.sql == ["ROLLBACK", *BEGUN, "USE src.public"] * begun and not locks._held
            clock.now += 0.5
    assert clock.now == ends and len(clock.sql) == 4 * begun


@pytest.mark.parametrize(("lc_messages", "english"), [
    ("C", True), ("C.UTF-8", True), ("POSIX", True), ("en_US.utf8", True), ("English_United States.1252", True),
    ("de_DE.UTF-8", False), ("ca_ES.UTF-8", False), ("cs_CZ", False), ("", False)])
def test_a_sources_messages_are_read_as_english_only_where_its_locale_is(lc_messages, english):
    assert pg_locks.messages_in_english(lc_messages) is english


def test_with_no_statement_time_limit_a_call_waits_for_a_table_as_long_as_the_source_lets_it(monkeypatch):
    """Neither the call nor the source is bounded: its waits for a table count for nothing, however much time goes between
    them, and anything else that has it begin again is bounded, as a wait to be let in is. A statement timeout, or a lock
    timeout, of the source's own ends them; where mnemiq has a limit, that is the one the call goes by."""
    class _Slow(_Clock):
        def execute(self, sql, *args):
            self.now += 0.02  # a round costs something beside its wait
            return super().execute(sql, *args)

    clock = _Slow()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))

    def lock(catalog, statement):
        clock.now += 0.5
        raise duckdb.Error(f'Failed to execute query "LOCK TABLE t": {ENGLISH}')

    def waits(locks, seconds: float) -> None:
        for _ in range(int(seconds * 2)):
            with pytest.raises(call_locks._BeginAgain):
                locks._take(types.SimpleNamespace(lock=lock), "src", "LOCK TABLE t")
            _begin_again(locks)

    locks = _locks(clock, limited=False)
    for _ in range(20):
        locks._waiting.waited[0] += 3  # for DuckDB's catalogue lock, between two waits for the table
        waits(locks, 150)
    locks = _locks(clock, limited=False)
    locks._limits["src"] = 5000
    waits(locks, 4.5)
    with pytest.raises(NoConnectionInTime, match="5s the source's statement timeout allows"):
        waits(locks, 1)
    locks = _locks(clock, limited=False)
    waits(locks, 60)
    started = clock.now
    with pytest.raises(NoConnectionInTime):
        for _ in range(100):  # what it read is not the source's, time after time, a second each
            _begin_again(locks)
            clock.now += 1
    assert 29 <= clock.now - started <= 33
    locks = _locks(clock)
    locks._limits["src"] = 5000  # tighter than the statement time limit, as the source has it
    waits(locks, 20)
    with pytest.raises(NoConnectionInTime, match="until the statement time limit ran out"):
        waits(_locks(clock), 31)


@pytest.mark.parametrize(("deadline", "limited", "waits", "ends"), [
    (200.0, True, False, "until its time ran out"), (None, True, True, "until the statement time limit ran out"),
    (None, False, False, "until the 30s it may go on beside its waits for a table ran out"),
    (None, False, True, "each of the 100 times its catalogue was read again for the statement")],
    ids=["the call's time", "the statement time limit", "no limit, let in at once", "no limit, each change waited for"])
def test_a_call_whose_table_is_changed_each_time_the_record_is_read_again_ends_and_may_be_sent_again(
        monkeypatch, deadline, limited, waits, ends):
    """An owner that never stops: DuckDB's record is behind however often it is read again, since the source has changed
    each time. What the call may take bounds that; a call with no limit of any kind, whose waits for a table count for
    nothing, by how often. It is told that nothing was sent and that it may be sent again, never that it is not
    permitted; and each time it held nothing as the record was read."""
    clock = _Clock()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    locks = _locks(clock, deadline=deadline, limited=limited)
    lock = locks._lock

    def held_up(catalog, statement):
        clock.now += 0.5
        raise duckdb.Error(f'Failed to execute query "LOCK TABLE t": {ENGLISH}')

    changes = 0
    with pytest.raises(NoConnectionInTime, match=f"{ends}, so the statement was not sent; it may be sent again"):
        while changes < 1000:
            changes += 1
            if waits:
                with pytest.raises(call_locks._BeginAgain):
                    locks._take(types.SimpleNamespace(lock=held_up), "src", "LOCK TABLE t")
                _begin_again(locks)
            locks._held["src"] = {("public", "t")}
            with pytest.raises(call_locks._BeginAgain), duckdb_module._Hold(lock, locks._waiting, False) as hold:
                locks.reads_record_again(hold, {"src": changes}, {})
            clock.now += 0.1 if waits else 0.5
            before = len(clock.sql)
            _begin_again(locks, lambda: clock.sql.append("the check without locks"))
            assert not locks._held and clock.sql[before:] == [
                "ROLLBACK", "CALL pg_clear_cache()", *BEGUN, "the check without locks", "ROLLBACK", *BEGUN]
    assert (changes == 101) is (waits and not limited) and not lock._shared and lock._owner is None


def test_a_read_that_gave_way_and_runs_out_of_time_as_it_begins_again_is_not_said_not_to_have_been_sent(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    locks = _locks(clock, deadline=clock.now + 1)
    monkeypatch.setattr(locks._waiting, "ahead", lambda: None)
    clock.now += 2
    locks.read_alone()
    with pytest.raises(NoConnectionInTime, match="was not sent again"):
        _begin_again(locks)


class _Gone:
    """A call's cursor whose source goes as `at` is sent."""

    def __init__(self, at: str, error: duckdb.Error) -> None:
        self.at, self.error = at, error

    def execute(self, sql, *args):
        if sql == self.at:
            raise self.error


@pytest.mark.parametrize(("at", "error"), [("ROLLBACK", duckdb.Error('Failed to execute query "ROLLBACK": ')),
                                           ("USE src.app", duckdb.IOException("connection refused"))])
@pytest.mark.parametrize("gave_way", [False, True], ids=["never sent", "sent once"])
def test_a_call_that_finds_the_source_gone_as_it_begins_again_says_whether_its_statement_was_sent(at, error, gave_way):
    locks = _locks(_Gone(at, error), setup=("USE src.app",))
    locks.gave_way = gave_way
    with pytest.raises(ConnectionError) as raised:
        _begin_again(locks)
    assert type(raised.value) is (SourceStoppedAnswering if gave_way else SourceNotReached)
    assert ("before a read that gave way" if gave_way else "was not sent") in str(raised.value)


@pytest.mark.parametrize("error", [duckdb.InterruptException("INTERRUPT Error: Interrupted!"), duckdb.BinderException("no")])
def test_a_call_that_begins_again_and_fails_for_another_reason_says_that(error):
    with pytest.raises(type(error)):
        _begin_again(_locks(_Gone("USE src.app", error), setup=("USE src.app",)))


@pytest.mark.parametrize("gave_way", [False, True], ids=["never sent", "sent once"])
def test_a_call_whose_source_refuses_its_check_says_whether_its_statement_was_sent(monkeypatch, gave_way):
    """A federated read has no setup, so a connect refused shows as its statement is checked."""
    def refused(*_):
        raise duckdb.IOException(f"{duckdb_module._CONNECT_REFUSED}: refused")

    locks = _locks()
    locks.gave_way = gave_way
    monkeypatch.setattr(duckdb_module, "check_projections", refused)
    monkeypatch.setattr(call_locks._Locks, "views", lambda *_: None)
    (statement,) = duckdb.extract_statements("SELECT 1")
    with pytest.raises(ConnectionError) as raised:
        duckdb_module._checked(_Reach(), statement, None, None, None, {}, locks)
    assert type(raised.value) is (SourceStoppedAnswering if gave_way else SourceNotReached)


ENGLISH, GERMAN = ("ERROR:  canceling statement due to lock timeout",
                   "FEHLER:  storniere Anfrage wegen Zeitüberschreitung einer Sperre")


@pytest.mark.parametrize(("said", "other_words", "took", "begins_again"), [
    (ENGLISH, False, 0.5, True), (GERMAN, True, 0.5, True), (GERMAN, True, 0.1, False), (GERMAN, False, 0.5, False)])
def test_a_lock_whose_wait_ran_out_is_told_by_the_sources_words_or_where_they_are_not_known_by_how_long_it_took(
        monkeypatch, said, other_words, took, begins_again):
    """Any other failure of the lock's statement is one: the lock could not be had, and the call goes on another way."""
    clock = _Clock()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    locks = _locks(clock)
    locks._other_words.update({"src"} if other_words else ())

    def lock(catalog, statement):
        clock.now += took
        raise duckdb.Error(f'Failed to execute query "LOCK TABLE t": {said}')

    if begins_again:
        with pytest.raises(call_locks._BeginAgain):
            locks._take(types.SimpleNamespace(lock=lock), "src", "LOCK TABLE t")
    else:
        assert locks._take(types.SimpleNamespace(lock=lock), "src", "LOCK TABLE t") is False
    assert locks._waiting.waited == [took if begins_again else 0.0]


@pytest.mark.parametrize(("said", "other_words", "took", "gives_way"), [
    (f"Failed to prepare COPY \"COPY (...)\": {ENGLISH}", False, 0.1, True),
    (f"Failed to prepare COPY \"COPY (...)\": {GERMAN}", True, 0.6, True),
    (f"Failed to fetch header for COPY: {GERMAN}", True, 0.6, True),
    (f"Failed to prepare COPY \"COPY (...)\": {GERMAN}", False, 0.6, False),  # an English source says it in English
    (f"Failed to prepare COPY \"COPY (...)\": {GERMAN}", True, 0.1, False),  # sooner than a wait runs out
    (f"Failed to prepare COPY \"COPY (...)\": {GERMAN}", True, 2.0, False),  # as late as the statement timeout
    ("Failed to prepare COPY \"COPY (...)\": ERROR:  canceling statement due to statement timeout", True, 0.6, False),
    (f"Failed to read row of COPY: {GERMAN}", True, 0.6, False)])  # it had started
def test_a_read_gives_way_once_where_a_part_of_it_may_have_waited_for_a_lock_in_vain(monkeypatch, said, other_words, took,
                                                                                     gives_way):
    clock = _Clock()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    locks = _locks(clock)
    locks._other_words.update({"src"} if other_words else ())
    locks._limits["src"] = 2000
    locks.sending(clock, duckdb.StatementType.SELECT)
    clock.now += took
    assert locks.gives_way(duckdb.Error(said)) is gives_way
    locks.gave_way = True
    assert not locks.gives_way(duckdb.Error(said))
    locks.gave_way = False
    locks.sending(clock, duckdb.StatementType.UPDATE)
    clock.now += took
    assert not locks.gives_way(duckdb.Error(said))


class _Ordered(_Clock):
    """A call's cursor recording what it is sent, with who holds the catalogue lock then."""

    def __init__(self, lock) -> None:
        super().__init__()
        self.lock = lock

    def execute(self, sql, *args):
        self.sql.append((sql, "exclusive" if self.lock._owner is not None else "free" if not self.lock._shared else "shared"))
        return self


def test_a_call_gives_back_its_transaction_before_it_asks_for_the_catalogue_lock_alone_to_read_the_record_again():
    """And holds that alone until the new record is made and compared, in a transaction rolled back after: so no other call
    makes it, and the call's own transaction has read nothing of a source."""
    lock = duckdb_module._CatalogueLock()
    cursor, waiting = _Ordered(lock), duckdb_module._Waiting(None, None)
    locks = call_locks._Locks(duckdb.connect(), cursor, ("USE src.app",), lock, waiting)
    with pytest.raises(call_locks._BeginAgain), duckdb_module._Hold(lock, waiting, exclusive=False) as hold:
        locks.reads_record_again(hold, "the source as it is", {})
    assert cursor.sql == []
    _begin_again(locks, lambda: cursor.execute("the check without locks"))
    assert cursor.sql == [("ROLLBACK", "free"), *((sql, "exclusive") for sql in (
        "CALL pg_clear_cache()", *BEGUN, "USE src.app", "the check without locks", "ROLLBACK", *BEGUN, "USE src.app"))]
    assert lock.generation == 1 and lock._owner is None and not lock._shared
    with duckdb_module._Hold(lock, waiting, exclusive=False) as hold:
        locks.reads_record_again(hold, "the source as it is", {})  # once for what the source says
    locks.statement(duckdb.StatementType.SELECT, later=False)
    with pytest.raises(call_locks._BeginAgain), duckdb_module._Hold(lock, waiting, exclusive=False) as hold:
        locks.reads_record_again(hold, "the source as it is", {})
    lock.generation += 1  # another call had it read again since
    _begin_again(locks, lambda: cursor.execute("the check without locks"))
    assert cursor.sql[10:] == [("ROLLBACK", "free"), *((sql, "shared") for sql in (*BEGUN, "USE src.app"))]


@pytest.mark.parametrize("limited", [True, False], ids=["a time limit", "no limit"])
def test_what_the_source_says_twice_ends_a_call_only_where_the_call_itself_had_the_record_read_between(monkeypatch, limited):
    """Another call had it read while the source was otherwise for a moment: the source says the same before and after, and
    the record is of neither. A call that finds it so each time ends all the same."""
    clock = _Clock()
    monkeypatch.setattr(call_locks, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    locks = _locks(clock, limited=limited)
    lock = locks._lock

    def said_the_same() -> bool:
        with duckdb_module._Hold(lock, locks._waiting, exclusive=False) as hold:
            locks.reads_record_again(hold, "the source as it is", {})
        return True

    def begin_again(read_by_another: bool) -> None:
        lock.generation += read_by_another
        locks._waiting.waited[0], locks._since = (locks._waiting.waited[0], locks._since) if limited else (0.0, None)
        clock.now += 0.1
        _begin_again(locks)

    for read_by_another in (True, False):
        with pytest.raises(call_locks._BeginAgain):
            said_the_same()
        begin_again(read_by_another)
    assert said_the_same() and clock.sql.count("CALL pg_clear_cache()") == 1
    locks.statement(duckdb.StatementType.SELECT, later=False)
    with pytest.raises(NoConnectionInTime, match="it may be sent again"):
        for _ in range(1000):
            with pytest.raises(call_locks._BeginAgain):
                said_the_same()
            begin_again(True)


class _Behind(_Ordered):
    """A call's cursor over a source with one column DuckDB has recorded otherwise: at each reading of the catalogue in turn
    the record is the next of `records` and the source's type the next of `live`, the last from then on. Another call reads
    it as this one first gives back what it holds, where `anothers`; and where `older`, each reading is right as it is made,
    and what the call finds under its locks is the record of before once more."""

    def __init__(self, records: str, live: str = "", *, made: bool = True, wrong: bool = False, anothers: bool = False,
                 read: bool = True, older: bool = False) -> None:
        super().__init__(duckdb_module._CatalogueLock())
        self.records, self.live, self.made, self.wrong, self.anothers = records, live or "s", made, wrong, anothers
        self.read, self.older = read, older

    def extract_statements(self, sql):
        return duckdb.extract_statements(sql)

    def execute(self, sql, *args):
        if sql == "ROLLBACK" and self.anothers:
            self.anothers, self.lock.generation = False, self.lock.generation + 1
        return super().execute(sql, *args)

    def unreadable(self, cursor, statement, hold, targets, told, call) -> tuple:
        with_locks, at = cursor.locks is not None, self.lock.generation
        super().execute("checked under its locks" if with_locks else "checked without")
        live = self.live[min(at, len(self.live) - 1)]
        each = duckdb_module._Stale("column c", (live,), self.records[min(at, len(self.records) - 1)], self.read, self.wrong, self.made)
        if self.older and not with_locks:
            return [], {}, lambda: None
        known = each.pair in hold._lock.as_new
        if known:
            duckdb_module._refuse(each, known=True)
        return [] if known else [each], {"src": live}, lambda: self.sql.append(("accounted for", True)) if with_locks else None

    def stands_in(self, monkeypatch) -> None:
        """For the check's two plans: the first finds nothing."""
        monkeypatch.setattr(duckdb_module, "_unplannable_columns", lambda *_: [])
        monkeypatch.setattr(duckdb_module, "_unreadable_columns", self.unreadable)

    def sent(self, monkeypatch) -> str:
        self.stands_in(monkeypatch)
        for name in ("ready", "views", "sending"):
            monkeypatch.setattr(call_locks._Locks, name, lambda *_: None)
        locks = call_locks._Locks(duckdb.connect(), self, (), self.lock, duckdb_module._Waiting(None, None))
        try:
            duckdb_module._send(self, "SELECT c FROM t", True, None, lock=self.lock, locks=locks)
        except duckdb.PermissionException as exc:
            assert "record of it is not the source's even once" in str(exc)
            return "refused"
        assert self.sql[-2:] == [("accounted for", True), ("SELECT c FROM t", "shared")]
        return "let by"


@pytest.mark.parametrize(("records", "live", "anothers", "readings", "known"), [
    ("aaa", "", False, 2, "a"), ("abb", "", False, 2, "b"), ("abcc", "", False, 3, "c"), ("aabb", "", False, 3, "b"),
    ("abab", "", False, 3, None), ("abcd", "", False, 3, None),  # no two readings on end alike
    ("abbb", "sttt", False, 3, "b"),  # the type changed on the source as it was first read again
    ("abbb", "", True, 3, "b"), ("aabb", "", True, 3, "b")])  # the first reading another call's: none of the two
def test_a_call_with_locks_counts_the_readings_that_show_how_a_type_is_recorded_as_one_without(monkeypatch, records, live,
                                                                                               anothers, readings, known):
    """All of them with no lock on a source and the catalogue lock its own, one after another; and what they show holds for
    the check under its locks, after which what the statement reads is accounted for before it is sent."""
    for wrong in (False, True):
        call = _Behind(records, live, wrong=wrong, anothers=anothers)
        assert call.sent(monkeypatch) == ("let by" if known and not wrong else "refused")
        assert call.lock.generation == readings and len(call.lock.as_new) == bool(known)
        assert [held for sql, held in call.sql if sql == "CALL pg_clear_cache()"] == ["exclusive"] * (readings - anothers)
        assert call.lock._owner is None and not call.lock._shared
        assert ("accounted for", True) not in call.sql if wrong or not known else True


def test_a_call_asks_for_the_catalogue_lock_alone_with_nothing_held_and_checks_under_its_locks_holding_it_shared(monkeypatch):
    call = _Behind("aaa")
    assert call.sent(monkeypatch) == "let by"
    assert call.sql == [
        ("checked under its locks", "shared"), ("ROLLBACK", "free"), *((sql, "exclusive") for sql in (
            "CALL pg_clear_cache()", *BEGUN, "checked without", "CALL pg_clear_cache()", "checked without", "ROLLBACK", *BEGUN)),
        ("checked under its locks", "shared"), ("accounted for", True), ("SELECT c FROM t", "shared")]


def test_a_later_statement_whose_record_is_behind_waits_for_no_other_call_to_have_it_read_again(monkeypatch):
    """Its call holds what the statements before it read: it is refused at once where another holds the catalogue lock, and
    else holds that alone until the statement is checked, and shared again as it is sent."""
    call = _Behind("ab", made=False)
    call.stands_in(monkeypatch)
    monkeypatch.setattr(duckdb_module, "_unreadable_columns", lambda *args: (
        lambda stale, *more: (stale if call.lock.generation == 0 else [], *more))(*call.unreadable(*args)))
    locks = call_locks._Locks(duckdb.connect(), call, (), call.lock, duckdb_module._Waiting(None, None))
    locks.statement(duckdb.StatementType.SELECT, later=True)
    (statement,) = duckdb.extract_statements("SELECT c FROM t")

    def check() -> None:
        with duckdb_module._Hold(call.lock, duckdb_module._Waiting(None, None), exclusive=False) as hold:
            duckdb_module.check_projections(duckdb_module._Bounded(call, None, None, {}, locks), statement, hold)
            assert call.lock._owner is not None
            hold.checked()
            assert call.lock._owner is None and call.lock._shared

    held, done = threading.Event(), threading.Event()

    def other() -> None:
        with duckdb_module._Hold(call.lock, duckdb_module._Waiting(None, None), exclusive=False):
            held.set()
            done.wait(10)

    beside = threading.Thread(target=other, daemon=True)
    beside.start()
    assert held.wait(5)
    started = time.monotonic()
    with pytest.raises(duckdb.PermissionException, match="may be sent again"):
        check()
    assert time.monotonic() - started < 1 and call.lock.generation == 0
    done.set()
    beside.join(5)
    check()
    assert call.lock.generation == 1 and call.lock._owner is None and not call.lock._shared


def test_a_record_that_stays_behind_is_refused_after_one_reading_of_the_calls_own(monkeypatch):
    """No type DuckDB can record otherwise, so nothing is known by it; and another call's reading shows nothing."""
    for anothers in (False, True):
        call = _Behind("aaa", made=False, wrong=True, anothers=anothers)
        assert call.sent(monkeypatch) == "refused" and call.lock.generation == 1 + anothers and not call.lock.as_new


@pytest.mark.parametrize(("raised", "goes_on"), [
    (duckdb.PermissionException("mnemiq does not send this statement: ..."), True),
    (duckdb.CatalogException("Table with name t does not exist!"), True), (duckdb.BinderException("no such column"), True),
    (duckdb.ConversionException("Could not convert string 'top' to ENUM"), True),
    (duckdb.InterruptException("INTERRUPT Error: Interrupted!"), False), (duckdb.OutOfMemoryException("Out of memory"), False),
    (duckdb.IOException("ERROR:  canceling statement due to user request"), False),
    (duckdb.IOException("server closed the connection unexpectedly"), False),
    (duckdb.Error("ERROR:  canceling statement due to statement timeout"), False),
    (duckdb_module._TargetUnread("src"), False)], ids=lambda value: type(value).__name__ if isinstance(value, Exception) else "")
def test_what_the_check_without_locks_meets_ends_the_call_where_the_source_did_not_answer_and_else_decides_nothing(
        monkeypatch, raised, goes_on):
    """The statement is checked under its locks next, which finds again what would refuse it, or finds it mended."""
    def check(*_, **__):
        raise raised

    monkeypatch.setattr(duckdb_module, "check_projections", check)
    locks = types.SimpleNamespace(ready=lambda *_: None, views=lambda *_: None)
    with contextlib.nullcontext() if goes_on else pytest.raises(type(raised), match=re.escape(str(raised))):
        duckdb_module._read_anew(None, types.SimpleNamespace(query="SELECT 1"), None, (), locks)


@pytest.mark.parametrize("read", [True, False], ids=["read", "only written"])
@pytest.mark.parametrize("made", [False, True])
def test_a_column_whose_record_is_behind_again_under_the_locks_is_refused_whether_it_is_read_or_written(monkeypatch, made, read):
    """Made right as the call held the catalogue lock alone, and older once it holds its tables, the source saying the same."""
    call = _Behind("a", made=made, wrong=not made, read=read, older=True)
    assert call.sent(monkeypatch) == "refused" and call.lock.generation == 1 and not call.lock.as_new


@pytest.mark.parametrize(("records", "made", "outcome"), [("aaa", False, "refused"), ("abab", True, "refused"), ("aaa", True, "let by")],
                         ids=["the record stays behind", "no two readings alike", "how DuckDB records the type"])
def test_a_column_only_written_is_let_by_for_nothing_but_a_record_known_to_be_how_duckdb_makes_it(monkeypatch, records, made,
                                                                                                  outcome):
    """DuckDB makes its values by that record. By each road the check ends on: with the call's locks, on a later statement of
    a string, whose check goes on in place, and with none."""
    call = _Behind(records, made=made, wrong=True, read=False)
    assert call.sent(monkeypatch) == outcome
    for later in (True, False):
        call = _Behind(records, made=made, wrong=True, read=False)
        call.stands_in(monkeypatch)
        locks = call_locks._Locks(duckdb.connect(), call, (), call.lock, duckdb_module._Waiting(None, None)) if later else None
        if later:
            locks.statement(duckdb.StatementType.SELECT, later=True)
        (statement,), refused = duckdb.extract_statements("SELECT c FROM t"), False
        with duckdb_module._Hold(call.lock, duckdb_module._Waiting(None, None), exclusive=False) as hold:
            try:
                duckdb_module.check_projections(duckdb_module._Bounded(call, None, None, {}, locks), statement, hold)
            except duckdb.PermissionException as exc:
                refused = "is not written through DuckDB" in str(exc)
        assert refused is (outcome == "refused"), later
        assert later is False or (("accounted for", True) in call.sql) is (outcome == "let by")


@pytest.mark.parametrize("how", ["read again", "held alone"])
def test_a_later_statement_of_a_string_has_the_record_read_again_only_where_no_other_call_is_waited_for(how):
    """Its call holds what the statements before it read, so it waits for no other call's hold: it is refused at once."""
    lock = duckdb_module._CatalogueLock()
    cursor, waiting = _Ordered(lock), duckdb_module._Waiting(None, None)
    locks = call_locks._Locks(duckdb.connect(), cursor, (), lock, waiting)
    locks.statement(duckdb.StatementType.SELECT, later=True)

    def ask(hold) -> None:
        if how == "read again":
            assert hold.read_again(cursor, at_once=True) is False and lock._owner is not None
            hold.checked()
            assert lock._owner is None and lock._shared
        else:
            with pytest.raises(duckdb_module._CheckAgain):
                hold.exclusive_now(wait=not locks.later)

    with duckdb_module._Hold(lock, waiting, exclusive=False) as hold:
        ask(hold)
        assert cursor.sql == ([("CALL pg_clear_cache()", "exclusive")] if how == "read again" else [])
    locks.statement(duckdb.StatementType.SELECT, later=True)
    held, done = threading.Event(), threading.Event()

    def other() -> None:
        with duckdb_module._Hold(lock, duckdb_module._Waiting(None, None), exclusive=False):
            held.set()
            done.wait(10)

    beside = threading.Thread(target=other, daemon=True)
    beside.start()
    assert held.wait(5)
    started = time.monotonic()
    with pytest.raises(duckdb.PermissionException, match="may be sent again"), \
            duckdb_module._Hold(lock, waiting, exclusive=False) as hold:
        ask(hold)
    assert time.monotonic() - started < 1
    done.set()
    beside.join(5)
    assert not lock._shared and lock._owner is None and lock.waiting() == 0


def test_a_view_the_first_lock_twice_failed_on_is_locked_once_the_facts_are_read():
    """LOCK TABLE of a view asks its owner's rights on the tables under it, which nothing read of the view shows: one
    failure can have another cause, two running are taken as its own, and one that goes through starts over."""
    known = call_locks._Known()
    names = {("public", "v"): _relation(kind="v"), ("public", "t"): _relation()}
    known.learn("src", "v", names)
    known.learn("src", "t", names)
    for taken, lockable in ((False, True), (True, True), (False, True), (False, False), (True, True)):
        known.first_lock("src", [("public", "v"), ("public", "t")], taken)
        assert known.lockable_first("src", ("public", "v")) is lockable
        assert known.lockable_first("src", ("public", "t"))
    for name, relation in {"m": _relation(kind="m"), "f": _relation(kind="f"), "c": _relation(may_select=False)}.items():
        known.learn("src", name, {("public", name): relation})
        assert not known.lockable_first("src", ("public", name))
    assert known.lockable_first("src", ("public", "never seen"))


class _Attaching:
    """A DuckDB connection's stand-in for an attach made again, each ATTACH taking the next of `takes` seconds."""

    def __init__(self, clock: _Clock, takes: list[float]) -> None:
        self.clock, self.takes, self.sql = clock, takes, []

    def execute(self, sql, *args):
        self.sql.append(sql.split("$q$")[1] if "$q$" in sql else sql.split()[0])
        if sql.startswith("ATTACH"):
            self.clock.now += self.takes.pop(0)
        return self


def test_an_attach_that_took_a_round_is_made_again_once_the_source_gives_what_it_reads(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(duckdb_module, "time", types.SimpleNamespace(monotonic=lambda: clock.now))
    quick, slow = _Attaching(clock, [0.05]), _Attaching(clock, [0.55, 0.05])
    duckdb_module._attach_waiting_a_round(quick, "src", lambda: quick.execute("ATTACH 'x' AS src"), 0)
    assert quick.sql == ["DETACH", "ATTACH"]
    duckdb_module._attach_waiting_a_round(slow, "src", lambda: slow.execute("ATTACH 'x' AS src"), 0)
    assert slow.sql == ["DETACH", "ATTACH", "BEGIN", "SET LOCAL lock_timeout = 0",
                        "LOCK TABLE pg_catalog.pg_settings IN ACCESS SHARE MODE", "COMMIT", "DETACH", "ATTACH"]


@pytest.mark.parametrize(("own", "round_ms"), [(0, 500), (200, 200), (2000, 500)])
def test_a_connection_waits_a_round_for_a_lock_or_as_long_as_the_source_has_it_where_that_is_less(own, round_ms):
    dsn = duckdb_module._waiting_a_round("host=h options='-c search_path=pg_catalog'", own)
    assert duckdb_module.parse_dsn(dsn)["options"] == f"-c search_path=pg_catalog -c lock_timeout={round_ms}"

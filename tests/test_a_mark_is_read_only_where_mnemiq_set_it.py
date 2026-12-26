"""A mark mnemiq keeps on a tree is read only where mnemiq set it, and a place only where the parser took it from a token.

`mnemiq.sql.marks`: every parse of a text the guard reads refuses text holding a directive sqlglot's parser reads from
a comment (its metadata marker, or the directive to build a call of no known meaning), and a parse holding a value on
a node beyond its places and the values sqlglot's parser was measured to set on that kind of node (a call's name on
any call; the value simplifying an index puts, on any node but a name or a query); each mark is a value of a type no
parser builds, read by its type and never by its key; a place is read only as two ints, and compared with a text or
spliced into it only where it is a token of that text spelling the node's name. The trees below are built with
sqlglot's own parser, so that a value set by a comment reaches each reader as it would if such a comment were parsed.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest
import sqlglot
from sqlglot import exp

SRC = Path(__file__).resolve().parent.parent / "src" / "mnemiq"


def test_a_parse_refuses_text_holding_the_marker():
    from mnemiq.sql.marks import RefusedText, parse, parse_one

    for text in ("SELECT a /* sqlglot.meta k=v */ FROM t", "SELECT a FROM t -- sqlglot.meta k", "/* x sqlglot.meta */ SELECT 1",
                 "SELECT a /* a /* sqlglot.meta k=v */ b */ FROM t", "SELECT 'sqlglot.meta' FROM t",
                 'SELECT a AS "sqlglot.meta" FROM t', 'SELECT CAST(a AS "INT /* sqlglot.meta k */") FROM t',
                 "SELECT COUNT(a) /* sqlglot.anonymous */ FROM t", "SELECT 'sqlglot.anonymous' FROM t",
                 'SELECT a AS "x sqlglot.anonymous" FROM t'):
        with pytest.raises(RefusedText):
            parse_one(text, read="duckdb")
        with pytest.raises(RefusedText):
            parse(text, read="duckdb")
    assert issubclass(RefusedText, sqlglot.errors.ParseError)


@pytest.mark.parametrize("dialect", ["duckdb", "postgres", "oracle", "mysql", "sqlite"])
@pytest.mark.parametrize("text", ["SELECT a /* a note */ FROM t -- another\n WHERE b > 1", "SELECT 1; SELECT 2",
                                  "SELECT a FROM t UNION SELECT b FROM u LIMIT 5"])
def test_a_parse_of_any_other_text_is_sqlglot_s(dialect, text):
    from mnemiq.sql.marks import parse, parse_one

    ours, theirs = parse(text, read=dialect), sqlglot.parse(text, read=dialect)
    assert [t.sql(dialect=dialect) for t in ours] == [t.sql(dialect=dialect) for t in theirs]
    assert parse_one(text, read=dialect) == sqlglot.parse_one(text, read=dialect)
    assert parse_one("a", read=dialect, into=exp.Identifier) == sqlglot.parse_one("a", read=dialect, into=exp.Identifier)
    with pytest.raises(sqlglot.errors.ParseError):
        parse_one("", read=dialect)


def test_a_value_set_any_other_way_is_no_mark():
    from mnemiq.sql.marks import carry, is_marked, mark, marked, unmark

    tree = sqlglot.parse_one("SELECT a FROM t UNION SELECT b FROM u")
    tree.meta.update({"a_mark": "7", "k": True})  # values of the kinds a parser sets: text, a bool
    assert marked(tree, "a_mark") is None and not is_marked(tree, "a_mark") and marked(tree, "k", 5) == 5
    tree.meta["a_mark"] = 7
    assert marked(tree, "a_mark") is None
    mark(tree, "a_mark", 7)
    assert marked(tree, "a_mark") == 7 and is_marked(tree, "a_mark")
    assert marked(copy.deepcopy(tree), "a_mark") == 7 and marked(tree.copy(), "a_mark") == 7
    other = sqlglot.parse_one("SELECT 1")
    other.meta["a_mark"] = "9"
    carry(tree, other, "a_mark")
    assert marked(other, "a_mark") == 7
    unmark(other, "a_mark")
    assert "a_mark" not in other.meta
    stray = sqlglot.parse_one("SELECT c")
    stray.meta["a_mark"] = "9"
    carry(sqlglot.parse_one("SELECT d"), stray, "a_mark")
    assert "a_mark" not in stray.meta
    unmarked = sqlglot.parse_one("SELECT e")
    unmarked.meta["a_mark"] = 9
    carry(unmarked, stray, "a_mark")
    assert "a_mark" not in stray.meta
    assert marked(None, "a_mark", 3) == 3 and not is_marked("text", "a_mark")


def test_a_place_is_two_ints_from_a_token():
    from mnemiq.sql.marks import placed, token_places

    tree = sqlglot.parse_one("SELECT c . /* sqlglot.meta start=1,end=0 */ id, d.x FROM t")
    commented, kept = [i for i in tree.find_all(exp.Identifier) if i.name in ("c", "x")]
    assert commented.meta["start"] is True and placed(commented) is None
    assert placed(kept) == (kept.meta["start"], kept.meta["end"])
    text = "SELECT a FROM t"
    assert token_places(text, "duckdb")[(7, 7)] == "a" and (7, 8) not in token_places(text, "duckdb")
    assert placed(tree.find(exp.Table).this, token_places("SELECT c . id, d.x FROM t", "duckdb")) is None  # offsets of another text
    named = sqlglot.parse_one(text).find(exp.Column).this
    assert placed(named, token_places(text, "duckdb")) == (7, 7) and placed(named, {(7, 7): "b"}) is None
    assert placed(None) is None and placed(exp.to_identifier("a")) is None


def test_a_name_inside_a_type_is_placed_only_at_a_token_spelling_it():
    """A type's name the parse keeps (a quoted type of the schema's own on PostgreSQL) has the place of its token, as
    `placed` reads one but inside a type; a name outside a type, one whose offsets are no token's or a token spelling
    another name, and a built-in type, which holds no name, have none."""
    from mnemiq.sql.marks import placed, placed_in_a_type, token_places

    text = 'SELECT o.a::public."my_type" AS a FROM t AS o'
    tree = sqlglot.parse_one(text, read="postgres")
    places = token_places(text, "postgres")
    schema, name = [i for i in tree.find_all(exp.Identifier) if i.find_ancestor(exp.DataType) is not None]
    assert placed_in_a_type(name, places) == (19, 27) and places[(19, 27)] == "my_type"
    assert placed_in_a_type(schema, places) == (12, 17) and placed(name, places) is None
    assert placed_in_a_type(name, {(19, 27): "other"}) is None and placed_in_a_type(name, {}) is None
    assert placed_in_a_type(tree.find(exp.Table).this, places) is None
    name.meta["start"] = True  # equal to 1 as a key: a place spelling the name there must still be no place
    assert placed_in_a_type(name, places) is None and placed_in_a_type(name, {(1, 27): "my_type"}) is None
    name.meta["start"], name.meta["end"] = 19, True
    assert placed_in_a_type(name, {(19, 1): "my_type"}) is None
    built_in = 'SELECT o.a::"INTEGER" AS a FROM t AS o'
    assert not [i for i in sqlglot.parse_one(built_in, read="postgres").find_all(exp.Identifier)
                if placed_in_a_type(i, token_places(built_in, "postgres")) is not None]


def _ids(nodes) -> set[int]:
    return {id(node) for node in nodes}


def test_a_name_is_the_text_s_own_only_where_a_second_reading_finds_it_moved():
    """`own_names`: the names of a text's parse that the parse placed from the text's own tokens, each found again, by
    a second reading of the text behind spaces, moved by as many characters. sqlglot reads a VECTOR's element type
    from its string modifier, so the names of that type carry offsets into the literal: one padded to stand at the
    offsets of the text's own quoted name, spelling it, is a token's place of the text (`placed_in_a_type` reads it
    there), but the second reading finds it where it was, so it is not the text's own. A name of a type the text
    writes is its own; a name whose place was moved is not; and a tree that is not the text's parse, node for node,
    holds none."""
    from mnemiq.sql.marks import own_names, parse_one, placed_in_a_type, token_places

    head, inner = "SELECT CAST(o.a AS ", 'STRUCT<"INTEGER" INT>'
    padded = " " * (len(head) - inner.index('"INTEGER"')) + inner
    text = f"""{head}"INTEGER") AS a, o.b::VECTOR('{padded}', 3) AS b FROM t AS o"""
    tree = parse_one(text, read="postgres")
    places = token_places(text, "postgres")
    [read_from_the_literal] = [i for i in tree.find_all(exp.Identifier) if i.find_ancestor(exp.DataType) is not None]
    assert placed_in_a_type(read_from_the_literal, places) == (19, 27) and places[(19, 27)] == "INTEGER"
    assert _ids(own_names(text, tree, "postgres")) == _ids(tree.find_all(exp.Identifier)) - {id(read_from_the_literal)}

    written = 'SELECT o.a::public."my_type" AS a FROM t AS o'
    typed = parse_one(written, read="postgres")
    assert _ids(own_names(written, typed, "postgres")) == _ids(typed.find_all(exp.Identifier))
    column = typed.find(exp.Column).this
    column.meta["start"], column.meta["end"] = 7, 7  # a place the parse did not set: the second reading does not move it
    assert _ids(own_names(written, typed, "postgres")) == _ids(typed.find_all(exp.Identifier)) - {id(column)}

    assert own_names(text, parse_one("SELECT o.a FROM t AS o", read="postgres"), "postgres") == []
    more = tree.copy()
    more.select("o.c", copy=False)
    assert own_names(text, more, "postgres") == []
    # Trees of the text's own shape that are not its parse: a name spelled otherwise, quoted otherwise, and a node of
    # another kind (each its own text's, read so).
    for text, other in (("SELECT o.a FROM t AS o", "SELECT o.b FROM t AS o"),
                        ("SELECT o.a FROM t AS o", 'SELECT o."a" FROM t AS o'),
                        ("SELECT TRUE AS a FROM t AS o", "SELECT NULL AS a FROM t AS o")):
        shaped = parse_one(other, read="postgres")
        assert len(list(shaped.walk())) == len(list(parse_one(text, read="postgres").walk()))
        assert own_names(other, shaped, "postgres") and own_names(text, shaped, "postgres") == [], other


def test_a_row_filter_is_held_only_where_mnemiq_placed_it():
    """A value under the row filter's key that mnemiq did not mark is no row filter: the tree is printed as it is."""
    from mnemiq.sql.rls import _AS_WRITTEN, with_filters_held

    tree = sqlglot.parse_one("SELECT id FROM claim WHERE (id > 0) AND (amount > 0)")
    tree.find(exp.Paren).meta[_AS_WRITTEN] = "x"
    held, texts = with_filters_held(tree)
    assert texts == {} and held.sql() == tree.sql()


@pytest.mark.parametrize("place", [None, (True, False), ("21", "22"), (22, 23), (21, 21)])
def test_a_federated_filter_is_spliced_only_at_a_token_of_its_text(monkeypatch, place):
    from mnemiq.sql import rls

    text = "x IN (SELECT id FROM pg.claim)"
    assert rls._expanded(text, {"pg": "public"}, "duckdb") == "x IN (SELECT id FROM pg.public.claim)"
    parsed = rls._parsed

    def moved(filt, dialect, wrapped=False):
        tree = parsed(filt, dialect, wrapped)
        db = tree.find(exp.Table).args["db"]
        assert (db.meta["start"], db.meta["end"]) == (21, 22)
        db.meta.pop("start"), db.meta.pop("end")
        if place is not None:
            db.meta["start"], db.meta["end"] = place
        return tree

    monkeypatch.setattr(rls, "_parsed", moved)
    with pytest.raises(ValueError):
        rls._expanded(text, {"pg": "public"}, "duckdb")


def test_the_row_cap_and_the_bounds_are_read_only_as_marks():
    from mnemiq.sql.guard import NULL_ORDER_WRITTEN, ROW_CAP, WROTE_LIMIT, check_shape
    from mnemiq.sql.lint import lint
    from mnemiq.sql.marks import marked

    shaped = check_shape("SELECT n FROM claim ORDER BY n DESC NULLS FIRST LIMIT 5", dialect="duckdb")
    assert marked(shaped, ROW_CAP) is None and marked(shaped, WROTE_LIMIT) is True
    assert marked(shaped, NULL_ORDER_WRITTEN) is True and lint(shaped) is None
    unwritten = check_shape("SELECT n FROM claim ORDER BY n DESC LIMIT 5", dialect="sqlite")
    assert marked(unwritten, NULL_ORDER_WRITTEN) is False
    refused = lint(unwritten)
    for value in (True, "true", 1):
        unwritten.meta[NULL_ORDER_WRITTEN] = value
        assert lint(unwritten) == refused
    capped = check_shape("SELECT n FROM claim", dialect="duckdb")
    assert marked(capped, ROW_CAP) == 1000 and marked(capped, WROTE_LIMIT) is False


def test_the_oracle_binding_marks_are_read_only_as_marks():
    from mnemiq.sql.authz_guard import OCCURRENCE, POLICYS, _occurrence, _policys, mark_decided
    from mnemiq.sql.marks import marked

    tree = sqlglot.parse_one("SELECT C.ID FROM CLAIM C JOIN (SELECT ID FROM CLAIM) D ON C.ID = D.ID", read="oracle")
    mark_decided(tree, {"CLAIM": {"ID"}})
    entries = list(tree.find_all(exp.Table, exp.Subquery))
    assert sorted(_occurrence(e) for e in entries if _occurrence(e) is not None) == [0, 1, 2]
    table = sqlglot.parse_one("SELECT 1 FROM T", read="oracle").find(exp.Table)
    table.meta[OCCURRENCE] = 1
    assert _occurrence(table) is None
    subquery = sqlglot.parse_one("SELECT x.a FROM (SELECT a FROM t) x", read="oracle").find(exp.Subquery)
    subquery.meta[POLICYS] = "T"
    assert _policys(subquery) is None and marked(subquery, POLICYS) is None


_PARSERS = ("parse", "parse_one", "parse_into", "maybe_parse", "condition", "transpile")


def _calls(path: Path):
    """Every place a module names one of sqlglot's parsers, called or not: an attribute of that name on anything (the
    package under any alias, `exp`, a dialect object stored first), or one imported by that name under any alias."""
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Attribute) and node.attr in _PARSERS:
            owner = node.value
            if not (isinstance(owner, ast.Name) and owner.id == "urllib"):  # `urllib.parse`, the module
                yield node.lineno, f"<...>.{node.attr}"
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "sqlglot":
            for alias in node.names:
                if alias.name in _PARSERS or alias.name == "*":
                    yield node.lineno, f"from {node.module} import {alias.name}"


def test_every_text_the_guard_reads_is_parsed_through_marks():
    """The guard (`mnemiq.sql`) and Superset mode (`mnemiq.superset`) parse text only through `marks`: neither names
    sqlglot's parse, parse_one, parse_into, maybe_parse, condition or transpile, on the package, `exp` or a dialect,
    called or not, nor imports one."""
    found = [(str(path.relative_to(SRC)), line, call)
             for package in ("sql", "superset") for path in sorted((SRC / package).rglob("*.py"))
             if path.name != "marks.py" for line, call in _calls(path)]
    assert found == []


def test_the_parser_names_check_finds_each_spelling(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text("import sqlglot as sg\nfrom sqlglot import parse_one as p\nfrom sqlglot.expressions import *\n"
                      "d = sg.Dialect.get_or_raise('duckdb')\nd.parse('x')\nf = sg.parse_one\nsg.exp.maybe_parse('x')\n"
                      "import urllib.parse\nurllib.parse.quote('x')\n")
    assert sorted(line for line, _ in _calls(sample)) == [2, 3, 5, 6, 7]


_VALUES = ("meta", "_meta", "meta_get", "update_positions", "__dict__")


def _value_reads(path: Path, trees: bool):
    """Every place a module reaches a node's values: the attributes, `getattr` / `setattr` / `hasattr` / `delattr`
    naming one, `vars(...)`; and, in a module that reads parsed trees (`trees`), a node's comments."""
    names = _VALUES + (("comments",) if trees else ())
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Attribute) and node.attr in names:
            yield node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "vars":
                yield node.lineno
            if node.func.id in ("getattr", "setattr", "hasattr", "delattr") and len(node.args) > 1 and isinstance(
                    node.args[1], ast.Constant) and node.args[1].value in names:
                yield node.lineno


def test_no_reader_reads_a_node_s_values_but_through_marks():
    """No module of mnemiq reads or writes a node's values (`meta`, `_meta`, `meta_get`, `update_positions`,
    `__dict__`, `vars()`, or any of them through `getattr` and its kin) but `marks`, so each is read by its type; and
    no module of the guard or Superset mode reads a node's comments."""
    found = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name == "marks.py" and path.parent.name == "sql":
            continue
        trees = path.parent.name in ("sql", "superset")
        found += [(str(path.relative_to(SRC)), line) for line in _value_reads(path, trees)]
    assert found == []


def test_the_value_reads_check_finds_each_spelling(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text("n.meta\nn._meta\nn.meta_get('k')\nn.update_positions(t)\nn.__dict__\nvars(n)\n"
                      "getattr(n, 'meta')\nsetattr(n, '_meta', {})\nn.comments\nadapter.comments\n")
    assert sorted(_value_reads(sample, trees=True)) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert sorted(_value_reads(sample, trees=False)) == [1, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("place", [None, (True, False), ("19", "23"), (20, 23), (19, 22), (21, 26)])
def test_superset_s_table_names_are_rewritten_only_at_a_token_of_the_text(monkeypatch, superset_oracle, place):
    from mnemiq.superset import names

    text = "SELECT c.ID FROM APP.CLAIM c"
    assert names.from_superset(text) == 'SELECT c.ID FROM "APP"."CLAIM" c'
    parsed = names.parse

    def moved(sql, read=None):
        trees = parsed(sql, read=read)
        name = trees[0].find(exp.Table).this
        if name.meta.get("start") == 21:
            name.meta.pop("start"), name.meta.pop("end")
            if place is not None:
                name.meta["start"], name.meta["end"] = place
        return trees

    monkeypatch.setattr(names, "parse", moved)
    with pytest.raises(names.UnreadableStatement):
        names.from_superset(text)


@pytest.mark.parametrize("end", [None, True, "40", 39])
def test_a_sort_key_s_null_order_is_read_only_after_its_own_token(end):
    from mnemiq.sql.guard import _first_key_writes_null_order

    sql = "SELECT n FROM claim ORDER BY claim.amount NULLS FIRST LIMIT 5"
    tree = sqlglot.parse_one(sql, read="duckdb")
    ident = tree.args["order"].expressions[0].this.this
    assert ident.meta["end"] == 40 and _first_key_writes_null_order(tree, sql, "duckdb") is True
    ident.meta.pop("end")
    if end is not None:
        ident.meta["end"] = end
    assert _first_key_writes_null_order(tree, sql, "duckdb") is False


def _parser_adding(monkeypatch, values: dict, kind=exp.Column) -> None:
    """sqlglot's parser, made to put `values` on the first node of `kind` of every tree it returns."""
    original = sqlglot.parser.Parser.parse

    def parse(self, raw_tokens, sql=None):
        trees = original(self, raw_tokens, sql)
        for tree in trees:
            node = tree.find(kind) if tree is not None else None
            if node is not None:
                node.meta.update(values)
        return trees

    monkeypatch.setattr(sqlglot.parser.Parser, "parse", parse)


TEXT = "SELECT id FROM claim WHERE id > 1 GROUP BY id LIMIT 5"
CANNOT_READ = "mnemiq cannot read this statement as written. Write it another way."


@pytest.mark.parametrize("kind,values", [
    (exp.Column, {"a_key_sqlglot_may_add": True}), (exp.Column, {"start": True}), (exp.Column, {"end": "3"}),
    (exp.Column, {"line": None}), (exp.Column, {"q": 7}),
    # a value the parser sets on some kinds of node, on another kind: a name and a query above all, where the values
    # of a comment the parser drops can come to stand
    (exp.Identifier, {"nonnull": True}), (exp.Identifier, {"final": True}), (exp.Identifier, {"top": True}),
    (exp.Identifier, {"quoted_column": True}), (exp.Identifier, {"bigquery_name": "ABS"}),
    (exp.Select, {"nonnull": True}), (exp.Select, {"final": True}), (exp.Select, {"top": True}),
    (exp.Column, {"top": True}), (exp.Column, {"bigquery_name": "ABS"}), (exp.Column, {"query_type": "x"}),
    (exp.Literal, {"top": True}), (exp.Limit, {"nonnull": True}), (exp.Table, {"nonnull": True}),
    # on its own kind, with another value
    (exp.Literal, {"nonnull": "x"}), (exp.Column, {"final": 1}), (exp.Limit, {"top": 1}),
    (exp.Column, {"quoted_column": "x"}), (exp.Select, {"query_type": "x"}),
])
def test_a_value_the_parser_puts_on_a_node_beyond_its_own_is_refused(monkeypatch, kind, values):
    """Refused as a statement mnemiq cannot read as written: nothing in its text asked for the value."""
    from mnemiq.sql.decide import decide
    from mnemiq.sql.marks import RefusedValue, parse, parse_one
    from mnemiq.sql.verdict import Refusal, RefusalCode

    assert sqlglot.parse_one(TEXT).find(kind) is not None
    _parser_adding(monkeypatch, values, kind)
    with pytest.raises(RefusedValue):
        parse_one(TEXT, read="duckdb")
    with pytest.raises(RefusedValue):
        parse(TEXT, read="postgres")
    verdict = decide(TEXT, {"claim": {"id"}}, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.PARSE_ERROR and verdict.message == CANNOT_READ


@pytest.mark.parametrize("kind,values", [
    (exp.Literal, {"nonnull": True}), (exp.GT, {"nonnull": True}), (exp.Column, {"nonnull": True}),
    (exp.Limit, {"top": True}), (exp.Column, {"quoted_column": True}), (exp.Table, {"quoted_table": True}),
    (exp.Select, {"query_type": exp.DataType.build("INT")}), (exp.Group, {"final": True}),
    (exp.Column, {"final": True}), (exp.GT, {"final": True}), (exp.Where, {"final": True}),
    (exp.Limit, {"final": True}), (exp.Table, {"final": True}), (exp.Column, {}),
])
def test_a_value_sqlglot_s_parser_sets_itself_on_its_kind_of_node_is_accepted(monkeypatch, kind, values):
    from mnemiq.sql.decide import decide
    from mnemiq.sql.marks import parse_one
    from mnemiq.sql.verdict import Approved

    assert not values or sqlglot.parse_one(TEXT).find(kind) is not None
    _parser_adding(monkeypatch, values, kind)
    assert parse_one(TEXT, read="duckdb") is not None
    assert isinstance(decide(TEXT, {"claim": {"id"}}, dialect="duckdb", target="duckdb"), Approved)


def test_a_function_s_name_as_written_is_accepted_on_a_call(monkeypatch):
    from mnemiq.sql.marks import parse_one

    _parser_adding(monkeypatch, {"bigquery_name": "ABS", "clickhouse_name": "abs"}, exp.Abs)
    assert parse_one("SELECT ABS(id) FROM claim", read="duckdb") is not None


def test_the_installed_sqlglot_is_the_release_the_values_were_measured_on():
    """The values sqlglot's parser sets were measured on one release, and pyproject allows that release only: another
    can set other values, or name its kinds of node otherwise."""
    import tomllib

    from mnemiq.sql.marks import MEASURED_ON

    assert tuple(int(part) for part in sqlglot.__version__.split(".")[:2]) == MEASURED_ON
    project = tomllib.loads((SRC.parent.parent / "pyproject.toml").read_text())["project"]
    assert "sqlglot>=%d.%d,<%d.%d" % (*MEASURED_ON, MEASURED_ON[0], MEASURED_ON[1] + 1) in project["dependencies"]


def _generated(dialect: str) -> list[str]:
    """Statements of shapes the parser sets values on, generated from sqlglot's own kinds and names: every binary and
    unary kind of expression over literals, as an index and as what is indexed, and as the projection of a grouped
    query used as an index; every name the dialect builds a call from, called and grouped the same way."""
    kinds = sorted({c for c in vars(exp).values() if isinstance(c, type) and issubclass(
        c, (exp.Binary, exp.Unary, exp.Alias, exp.IgnoreNulls, exp.RespectNulls)) and c not in (exp.Binary, exp.Unary)},
        key=lambda c: c.__name__)
    shapes = []
    for kind in kinds:
        for left, right in (("1", "2"), ("'a'", "'b'"), ("COUNT(a)", "1")):
            this, other = sqlglot.parse_one(left), sqlglot.parse_one(right)
            try:
                node = kind(this=this, expression=other) if issubclass(kind, exp.Binary) else kind(this=this)
                if kind is exp.Alias:
                    node.set("alias", exp.to_identifier("c"))
                shapes.append(node.sql(dialect=dialect))
            except Exception:  # a kind that cannot be built so, or that the dialect cannot print
                continue
    names = sorted(sqlglot.Dialect.get_or_raise(dialect).parser_class.FUNCTIONS)
    calls = [f"{name}({args})" for name in names for args in ("a", "1, 2", "COUNT(a), 1")]
    texts = [f"SELECT x[{e}], ({e})[1] FROM t" for e in shapes]
    texts += [f"SELECT x[(SELECT {e} FROM t GROUP BY a LIMIT 1)] FROM t" for e in shapes + calls]
    texts += [f"SELECT {e} FROM t" for e in calls]
    texts += ["SELECT x[(SELECT 1 UNION SELECT 2)], (SELECT [1])[1] FROM t", "SELECT TOP 5 a FROM t",
              "SELECT x[(SELECT COUNT(a) FROM t GROUP BY 1 HAVING COUNT(a) > 0 LIMIT 1)] FROM t"]
    return texts


@pytest.mark.parametrize("dialect", ["duckdb", "postgres", "oracle", "sqlite"])
def test_every_value_the_parser_sets_on_generated_statements_is_accepted(dialect):
    """Every statement of `_generated` that sqlglot's parser reads, a parse of which holds values it set itself, is
    read by `marks.parse` too: no value the parser sets of itself is refused."""
    from mnemiq.sql.marks import parse

    holding = set()
    for text in _generated(dialect):
        try:
            trees = sqlglot.parse(text, read=dialect)
        except Exception:  # a shape this dialect does not read
            continue
        values = {(type(node).__name__, key) for tree in trees if tree is not None for node in tree.walk()
                  for key in node.meta if key not in exp.POSITION_META_KEYS}
        if values:
            holding |= values
            assert parse(text, read=dialect) is not None, (text, values)
    # the values each engine's parser was seen to set here (SQLite's sets none)
    assert {key for _, key in holding} >= {"duckdb": {"nonnull", "final", "query_type"}, "postgres": {"nonnull", "final"},
                                           "oracle": {"nonnull", "top"}, "sqlite": set()}[dialect]


# A grouped query used as an index, whose projection simplifying the index marks, whatever kind of expression it is.
GROUPED_INDEXES = [
    ("duckdb", "SELECT arr[(SELECT COALESCE(COUNT(a), 0) FROM t GROUP BY a LIMIT 1)] AS v FROM t"),
    ("duckdb", "SELECT arr[(SELECT MAX(LENGTH(a)) FROM t GROUP BY a ORDER BY 1 LIMIT 1)] AS v FROM t"),
    ("postgres", "SELECT arr[(SELECT GREATEST(COUNT(a), 1) FROM t GROUP BY a LIMIT 1)] AS v FROM t"),
]


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("dialect,text", GROUPED_INDEXES)
def test_a_grouped_query_used_as_an_index_is_read(dialect, text, filtered):
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.decide import decide
    from mnemiq.sql.decide_write import decide_write
    from mnemiq.sql.policy import AccessPolicy
    from mnemiq.sql.verdict import Approved, ApprovedWrite

    schema = {"t": {"id", "a", "arr", "n"}}
    policy = AccessPolicy(row_filters={"t": "n > 0"} if filtered else {}, policy_schema=schema)
    assert isinstance(decide(text, schema, dialect=dialect, target=dialect, policy=policy), Approved)
    if not filtered:
        index = text[text.index("arr["):text.index("] AS v")] + "]"
        write = decide_write(f"UPDATE t SET n = {index} WHERE id = 1", schema,
                             GrantSet(frozenset(schema), writable=frozenset(schema)), policy=policy, dialect=dialect,
                             target=dialect, writes_enabled=True)
        assert isinstance(write, ApprovedWrite), write


# Statements whose parse holds values sqlglot's parser sets itself, on kinds of node the measurements found.
SETTING = [
    ("duckdb", "SELECT [1, 2][(1 + 1) * 1:2] AS v, x[-1] AS w, x[1 > 0] AS b FROM t"),
    ("postgres", "SELECT x[NOT 1 IS NULL] FROM t"),
    ("duckdb", "SELECT (SELECT [1])[1] FROM t"),
    ("duckdb", "SELECT (SELECT 1 UNION SELECT 2)[1] FROM t"),
    ("duckdb", "SELECT ('a' LIKE 'b')[1] FROM t"),
    ("clickhouse", "SELECT x[1 AND 1] FROM t"),
    ("postgres", "SELECT x[(SELECT COUNT(a) FROM t GROUP BY a HAVING COUNT(a) > 0)] FROM t"),
    ("trino", "SELECT x[(SELECT LENGTH(a) + 1 AS n FROM t GROUP BY a)] FROM t"),
    ("oracle", "SELECT TOP 5 id FROM t"),
    ("bigquery", "SELECT COUNT(`t.c`) FROM `d.t`"),
    ("bigquery", "SELECT MOD(a, 2), DIV(a, 2) FROM t"),
    ("clickhouse", "SELECT count(*), modulo(a, 2), like(a, 'x') FROM t"),
]


@pytest.mark.parametrize("dialect,text", SETTING)
def test_a_statement_whose_parse_holds_only_what_the_parser_sets_is_accepted(dialect, text):
    from mnemiq.sql.marks import PARSER_VALUES, parse_one

    values = [(node, key) for node in sqlglot.parse_one(text, read=dialect).walk() for key in node.meta
              if key not in exp.POSITION_META_KEYS]
    assert values  # the parser set some
    assert all(any(k == key and isinstance(node, kind) for kind, k in PARSER_VALUES) for node, key in values)
    assert parse_one(text, read=dialect) is not None


@pytest.mark.parametrize("dialect", ["duckdb", "postgres", "oracle"])
def test_a_name_inside_a_quoted_type_stands_nowhere_in_the_text(dialect):
    """A quoted type is parsed again from its own text, so a name in it carries offsets into that text, not into the
    statement's: a word of the statement at the same offset is read as what it is."""
    from mnemiq.sql.guard import a_table_named_in_text, words_read_as_columns

    quoted = "x=1 OR  current_date = 'x' AND CAST(id AS \"DECIMAL(t.u, 2)\") IS NOT NULL"
    plain = "x=1 OR  current_date = 'x' AND CAST(id AS DECIMAL(10, 2)) IS NOT NULL"
    assert words_read_as_columns(quoted, dialect, {"current_date"}, dialect) == ["current_date"]
    assert words_read_as_columns(plain, dialect, {"current_date"}, dialect) == ["current_date"]
    if dialect != "duckdb":
        assert a_table_named_in_text("x=1 OR  true.secret = 'x' AND CAST(id AS \"DECIMAL(t.u, 2)\") IS NOT NULL",
                                     dialect, frozenset({"true"})) == "true"


def test_a_word_a_filter_drops_beside_a_quoted_type_is_still_named():
    from mnemiq.sql.rls import _unaccounted_names

    assert "secret" in _unaccounted_names('decode(b, secret) IS NULL AND CAST(id AS "DECIMAL(t.u, 2)") IS NOT NULL',
                                          "duckdb")


def test_a_name_inside_a_type_stands_nowhere_in_the_text_even_where_it_spells_the_word_there():
    """A quoted type is read again from its own text; a name in it spelling a word of the statement at the same offset
    is still not that word."""
    from mnemiq.sql.rls import _unaccounted_names

    assert "secret" in _unaccounted_names(
        'decode(b, secret) IS NULL AND CAST(id AS "DECIMAL(t.secret, 2)") IS NOT NULL', "duckdb")


@pytest.mark.parametrize("held_in", ["a comment", "a name", "a literal", "a list of text", "a directive",
                                     "a directive in a name"])
def test_a_parse_holding_the_marker_in_a_node_is_refused(monkeypatch, held_in):
    """However the marker came to be on a node, in its comments or in a text argument, the parse is refused as text
    holding it is."""
    from mnemiq.sql.decide import decide
    from mnemiq.sql.marks import RefusedText, parse_one
    from mnemiq.sql.verdict import Refusal, RefusalCode

    original = sqlglot.parser.Parser.parse

    def parse(self, raw_tokens, sql=None):
        trees = original(self, raw_tokens, sql)
        for tree in trees:
            if held_in == "a comment" and tree.find(exp.Column) is not None:
                tree.find(exp.Column).comments = [" sqlglot.meta "]
            if held_in == "a directive" and tree.find(exp.Column) is not None:
                tree.find(exp.Column).comments = [" sqlglot.anonymous "]
            if held_in == "a directive in a name" and tree.find(exp.Identifier) is not None:
                tree.find(exp.Identifier).set("this", "x sqlglot.anonymous")
            if held_in == "a name" and tree.find(exp.Identifier) is not None:
                tree.find(exp.Identifier).set("this", "sqlglot.meta")
            if held_in == "a literal" and tree.find(exp.Literal) is not None:
                tree.find(exp.Literal).set("this", "x sqlglot.meta")
            if held_in == "a list of text" and tree.find(exp.Column) is not None:
                # As a hint Oracle's parser keeps as text holds its parts: a list of strings.
                tree.find(exp.Column).set("expressions", ["a", "x sqlglot.meta"])
        return trees

    monkeypatch.setattr(sqlglot.parser.Parser, "parse", parse)
    with pytest.raises(RefusedText) as refused:
        parse_one("SELECT id FROM claim WHERE id > 1", read="duckdb")
    assert type(refused.value) is RefusedText  # refused for the marker, as text holding it is
    verdict = decide("SELECT id FROM claim WHERE id > 1", {"claim": {"id"}}, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.PARSE_ERROR and verdict.message == (
        "This statement holds text that is not accepted, in a comment, a quoted name or a literal. Remove it and write "
        "the statement again.")


@pytest.mark.parametrize("marker_on,value_on", [(exp.Column, exp.Select), (exp.Select, exp.Column),
                                                (exp.Literal, exp.Where), (exp.Where, exp.Literal)])
def test_a_parse_holding_the_marker_is_refused_for_it_whatever_node_holds_a_value(monkeypatch, marker_on, value_on):
    """The marker on any node is found before any value is read: the parse is refused as text holding the marker is,
    whichever node the walk reaches first."""
    from mnemiq.sql.decide import decide
    from mnemiq.sql.decide_write import decide_write
    from mnemiq.authz.grants import GrantSet
    from mnemiq.sql.marks import COMMENT_REFUSED, RefusedText, parse_one
    from mnemiq.sql.policy import AccessPolicy
    from mnemiq.sql.verdict import Refusal

    original = sqlglot.parser.Parser.parse

    def parse(self, raw_tokens, sql=None):
        trees = original(self, raw_tokens, sql)
        for tree in trees:
            if tree is not None and tree.find(marker_on) is not None and tree.find(value_on) is not None:
                tree.find(marker_on).comments = [" sqlglot.meta "]
                tree.find(value_on).meta["k"] = True
        return trees

    monkeypatch.setattr(sqlglot.parser.Parser, "parse", parse)
    text = "SELECT id FROM claim WHERE id > 1"
    with pytest.raises(RefusedText) as refused:
        parse_one(text, read="duckdb")
    assert type(refused.value) is RefusedText
    verdict = decide(text, {"claim": {"id"}}, dialect="duckdb", target="duckdb")
    assert isinstance(verdict, Refusal) and verdict.message == COMMENT_REFUSED, verdict
    if exp.Select not in (marker_on, value_on):  # a write holds no query
        write = decide_write("UPDATE claim SET id = 2 WHERE id > 1", {"claim": {"id"}},
                             GrantSet(frozenset({"claim"}), writable=frozenset({"claim"})),
                             policy=AccessPolicy(row_filters={}, policy_schema={"claim": {"id"}}), dialect="duckdb",
                             target="duckdb", writes_enabled=True)
        assert isinstance(write, Refusal) and write.message == COMMENT_REFUSED, write


def test_a_directive_the_parse_would_keep_on_no_node_is_refused_in_the_text():
    """Text holding a directive is refused before any of it is read: also where the parser drops the comment holding
    it (a call on a qualified name), as a statement or as a type read again from its text."""
    from mnemiq.sql.marks import RefusedText, build_type, parse, parse_one

    for text in ("SELECT x /* sqlglot.anonymous */ .abs() FROM t", "SELECT x /* sqlglot.meta k */ .abs() FROM t"):
        nodes = list(sqlglot.parse_one(text, read="duckdb").walk())
        assert not any("sqlglot." in comment for node in nodes for comment in node.comments or ())
        for parsing in (parse_one, parse):
            with pytest.raises(RefusedText) as refused:
                parsing(text, read="duckdb")
            assert type(refused.value) is RefusedText
    with pytest.raises(RefusedText) as refused:
        build_type("DECIMAL(x /* sqlglot.anonymous */.abs(), 2)", "duckdb")
    assert type(refused.value) is RefusedText


def test_a_directive_on_any_statement_of_the_text_is_found_before_any_value(monkeypatch):
    from mnemiq.sql.marks import RefusedText, parse

    original = sqlglot.parser.Parser.parse

    def adding(self, raw_tokens, sql=None):
        first, second = original(self, raw_tokens, sql)
        first.meta["k"] = True  # a value alone, on the first statement
        second.find(exp.Column).comments = [" sqlglot.meta "]  # the marker, on the second
        return [first, second]

    monkeypatch.setattr(sqlglot.parser.Parser, "parse", adding)
    with pytest.raises(RefusedText) as refused:
        parse("SELECT 1; SELECT id FROM claim", read="duckdb")
    assert type(refused.value) is RefusedText


def test_a_type_is_read_again_from_its_rendering_only_as_any_text_is():
    """Re-reading a type from its rendering refuses what a parse refuses, and a refused reading keeps the type as it was."""
    from mnemiq.sql.marks import RefusedText, build_type
    from mnemiq.sql.reading import _types_as_written

    assert build_type("DECIMAL(10, 2)", "duckdb") == exp.DataType.build("DECIMAL(10, 2)", dialect="duckdb")
    with pytest.raises(RefusedText):
        build_type("x /* sqlglot.meta k */", "duckdb")
    tree = sqlglot.parse_one("SELECT CAST(a AS INT) FROM x")
    tree.find(exp.DataType).replace(
        exp.DataType(this=exp.DataType.Type.USERDEFINED, kind="DECIMAL(10 /* sqlglot.meta k */, 2)"))
    kept = tree.find(exp.DataType)
    assert _types_as_written(tree, "duckdb").find(exp.DataType) is kept


def test_a_type_read_again_holding_a_value_the_parser_does_not_set_is_kept_as_it_was(monkeypatch):
    from mnemiq.sql.marks import RefusedText, build_type
    from mnemiq.sql.reading import _types_as_written

    tree = sqlglot.parse_one("SELECT CAST(a AS DECIMAL(10, 2)) FROM x")
    kept = tree.find(exp.DataType)
    build = exp.DataType.build.__func__

    def adding(cls, *args, **kwargs):
        built = build(cls, *args, **kwargs)
        built.meta["k"] = True
        return built

    monkeypatch.setattr(exp.DataType, "build", classmethod(adding))
    with pytest.raises(RefusedText):
        build_type("DECIMAL(10, 2)", "duckdb")
    assert _types_as_written(tree, "duckdb").find(exp.DataType) is kept

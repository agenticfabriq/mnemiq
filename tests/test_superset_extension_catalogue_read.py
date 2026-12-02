"""The extension's `catalogue_read` (`agenticfabriq.mnemiq.reads`), with Superset's lookups and the database's connection
stood in.

On Oracle, mnemiq reads live, on every request, the functions a schema defines, what each name a statement calls
reaches through a synonym, and the schema's virtual columns. Superset's access check refuses Oracle's dictionary views
to a caller granted datasets rather than the database, since no dataset of theirs names them, so mnemiq reads them
through this tool: the caller names a database, a schema and one kind of catalogue (and, for the synonyms, the names a
statement calls), never a statement, and the tool runs fixed statements on the connection `execute_sql` opens for the
caller and answers the rows, a page at a time. mnemiq's reading of the answer is
`tests/test_superset_oracle_catalogue.py`'s.
"""

from __future__ import annotations

import ast
import json
import random
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from mnemiq.sql.identifiers import oracle_lower
from mnemiq.superset.extension import CATALOGUE_KINDS, EXTENSION_TOOLS, MAX_CALLED_NAMES
from tests.superset_extension_path import use_extension_source

use_extension_source()

from agenticfabriq.mnemiq import reads, writes  # noqa: E402

REQUEST = {"database_id": 7, "schema": "SHOP", "kind": "functions"}
SYNONYMS = {**REQUEST, "kind": "synonyms", "names": ["add_days"]}
# The object types a name can name and that hold no code to run: what a synonym of one reaches is no function.
DATA = {"TABLE", "VIEW", "SEQUENCE", "MATERIALIZED VIEW"}


def refusal(request):
    with pytest.raises(writes.Refused) as caught:
        reads.read("catalogue_read", request)
    return caught.value.answer


class Dictionary:
    """An Oracle data dictionary stood in: every object `(owner, name)` as Oracle stores it, with its type, and every
    synonym `(owner, name) -> (target owner, target name, db link)`. `unlisted_synonyms` and `unlisted_objects` take
    part in Oracle's own resolution (`oracle_reaches`) and are not listed by the session's dictionary views. Each
    statement is answered by what it reads, every statement and its binds recorded."""

    def __init__(self, *, functions=(), packages=(), members=(), tables=(), types=(), operators=(), synonyms=(),
                 unlisted_synonyms=(), unlisted_objects=(), oracle_owned=("SYS",), virtual=()) -> None:
        self.objects = {**{key: "FUNCTION" for key in functions}, **{key: "PACKAGE" for key in packages},
                        **{key: "TABLE" for key in tables}, **{key: "TYPE" for key in types},
                        **{key: "OPERATOR" for key in operators}}
        self.members = list(members)
        self.synonyms = {(o, n): (to, tn, link) for o, n, to, tn, link in synonyms}
        self.unlisted_synonyms = {(o, n): (to, tn, link) for o, n, to, tn, link in unlisted_synonyms}
        self.unlisted_objects = dict(unlisted_objects)
        self.oracle_owned = list(oracle_owned)
        self.virtual = list(virtual)
        self.asked: list[tuple[str, dict]] = []

    def __call__(self, sql: str, **binds):
        self.asked.append((sql, dict(binds)))
        if "all_procedures" in sql:
            asked = {value for key, value in binds.items() if key != "owner"}
            found = ({(n.lower(),) for (o, n), kind in self.objects.items()
                      if kind in ("FUNCTION", "TYPE", "OPERATOR") and o == binds["owner"]}
                     | {(n.lower(),) for o, n in self.members if o == binds["owner"]})
            return sorted(row for row in found if not asked or row[0] in asked)
        if "object_type = 'SYNONYM'" in sql:  # by `lower(object_name)`, Oracle's lower case, as it answers it
            names = {value for key, value in binds.items() if key != "owner"}
            found = [(o, n) for o, n in self.synonyms if o in (binds["owner"], "PUBLIC") and oracle_lower(n) in names]
            return [(o, n, oracle_lower(n)) for o, n in found] if "lower(object_name) FROM" in sql else found
        if "synonym_name = :name" in sql:
            found = self.synonyms.get((binds["owner"], binds["name"]))
            return [found] if found else []
        if "db_link IS NOT NULL" in sql:  # direct mode's link synonyms, then the synonyms naming them
            return [(o, n) for (o, n), (_, _, link) in self.synonyms.items() if link is not None]
        if "(table_owner, table_name) IN" in sql:
            pairs = {(binds[f"o{i}"], binds[f"n{i}"]) for i in range(len(binds) // 2)}
            return [(o, n) for (o, n), (to, tn, _) in self.synonyms.items() if (to, tn) in pairs]
        if "WHERE table_name IN" in sql:
            names = set(binds.values())
            return [(o, n) for (o, n), (_, tn, _) in self.synonyms.items() if tn in names]
        if sql.startswith("SELECT 1 FROM all_objects"):  # direct mode's end-of-chain check
            kind = self.objects.get((binds["owner"], binds["name"]))
            return [(1,)] if kind else []
        if "FROM all_synonyms s" in sql:  # direct mode's whole read
            return [(o.lower(), n.lower(), to and to.lower(), tn.lower(), link)
                    for (o, n), (to, tn, link) in self.synonyms.items()]
        if sql.startswith("SELECT object_type FROM all_objects"):
            kind = self.objects.get((binds["owner"], binds["name"]))
            return [(kind,)] if kind else []
        if "all_users" in sql:
            return [(o,) for o in self.oracle_owned]
        if "all_tab_cols" in sql:
            found = [(o, t, c, e) for o, t, c, e in self.virtual if o == binds["owner"]]
            if "lower(table_name)" not in sql:  # as stored
                return [(t, c, e) for _, t, c, e in found]
            if "data_default, table_name" in sql:
                return [(t.lower(), c.lower(), e, t) for _, t, c, e in found]
            return [(t.lower(), c.lower(), e) for _, t, c, e in found]
        raise AssertionError(f"a statement the dictionary does not know: {sql}")

    def oracle_reaches(self, name: str, schema: str = "SHOP") -> str | None:
        """What Oracle reaches for an unqualified call of `name` from a session whose user and current schema is
        `schema`, through every object there is, listed or not: `function` for code a call runs (outside Oracle's own
        schemas, where the name is a PUBLIC synonym's), `link` for a database link, `unresolved` where no object
        answers, None for data. Oracle takes the PUBLIC synonym of a name a schema holds no object of."""
        synonyms = {**self.synonyms, **self.unlisted_synonyms}
        objects = {**self.objects, **self.unlisted_objects}
        owner, current, public_first, seen = schema, name.upper(), None, set()
        while (owner, current) not in seen:
            seen.add((owner, current))
            if (owner, current) in synonyms:
                target_owner, target, link = synonyms[(owner, current)]
                if link is not None:
                    return "link"
                public_first = bool(public_first)
                owner, current = target_owner or owner, target
                continue
            if (owner, current) in objects:
                if objects[(owner, current)] in DATA:
                    return None
                return None if public_first and owner in self.oracle_owned else "function"
            if owner == "PUBLIC":
                return "unresolved"
            public_first = True if public_first is None else public_first
            owner = "PUBLIC"
        return "unresolved"


def direct_mode(dictionary: Dictionary, schema: str = "SHOP"):
    """mnemiq's direct Oracle adapter over `dictionary`: no database."""
    from mnemiq.adapters.oracle import OracleAdapter

    adapter = OracleAdapter.__new__(OracleAdapter)
    adapter._schema = schema
    adapter._user = schema
    adapter._rows = dictionary
    return adapter


def synonyms(dictionary: Dictionary, *names: str, schema: str = "SHOP") -> dict[str, set[str]]:
    """Each name the tool answers a row for, and what its rows say it reaches."""
    found: dict[str, set[str]] = {}
    for name, reaches in reads.catalogue_rows(dictionary, "synonyms", schema, names=list(names)):
        found.setdefault(name, set()).add(reaches)
    return found


SHAPES = Dictionary(
    functions=[("SHOP", "TAX"), ("OTHER", "UDF"), ("SYS", "ORACLE_FN")],
    packages=[("SHOP", "PKG"), ("SYS", "DBMS_OUTPUT")],
    members=[("SHOP", "PKG_MEMBER")],
    tables=[("SHOP", "ORDERS"), ("OTHER", "T")],
    synonyms=[
        ("SHOP", "ALIAS", "SHOP", "TAX", None),             # a private alias of a function
        ("SHOP", "CHAIN_A", "SHOP", "CHAIN_B", None),       # a chain...
        ("SHOP", "CHAIN_B", "OTHER", "UDF", None),          # ...through to another schema's function
        ("SHOP", "LOOP_A", "SHOP", "LOOP_B", None),         # a cycle
        ("SHOP", "LOOP_B", "SHOP", "LOOP_A", None),
        ("SHOP", "TO_TABLE", "SHOP", "ORDERS", None),       # a synonym of a table
        ("SHOP", "LINKED", None, "REMOTE_FN", "FAR"),       # over a database link
        ("SHOP", "TO_LINK", "SHOP", "LINKED", None),        # a chain ending at one
        ("PUBLIC", "PUB_UDF", "OTHER", "UDF", None),        # PUBLIC, ending outside Oracle's own schemas
        ("PUBLIC", "DBMS_OUTPUT", "SYS", "DBMS_OUTPUT", None),  # PUBLIC, Oracle's own
        ("PUBLIC", "PUB_LINK", None, "X", "FAR"),           # PUBLIC over a link
        ("SHOP", "FALLBACK", "SHOP", "NOTHING_HERE", None),  # no such object: Oracle takes PUBLIC NOTHING_HERE
        ("PUBLIC", "NOTHING_HERE", "OTHER", "UDF", None),
        ("SHOP", "DANGLING", "SHOP", "NO_SUCH", None),      # nothing at the end, here or PUBLIC
        ("SHOP", "SHADOW", "SHOP", "ORDERS", None),         # a private synonym of a table...
        ("PUBLIC", "SHADOW", "OTHER", "UDF", None),         # ...over a PUBLIC one Oracle never consults for it
        ("SHOP", "ADD_DAYS", "OTHER", "HOP", None),         # to a name in another schema the session's views do not
        ("SHOP", "TO_MISSING", "OTHER", "GONE", None),      # list, which Oracle resolves; and to one it does not
        ("OTHER", "ELSEWHERE", "OTHER", "UDF", None),       # another schema's own: never asked for
    ],
    unlisted_synonyms=[("OTHER", "HOP", "THIRD", "UDF", None)],
    unlisted_objects=[(("THIRD", "UDF"), "FUNCTION")],
    virtual=[("SHOP", "ORDERS", "TOTAL", '"QTY"*"PRICE"'), ("SHOP", "ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'),
             ("SHOP", "Lines", "COST", '"SHOP"."TAX"("ID")'), ("OTHER", "T", "V", '"X"+1')],
)
EVERY_NAME = ["alias", "chain_a", "chain_b", "loop_a", "loop_b", "to_table", "linked", "to_link", "pub_udf",
              "dbms_output", "pub_link", "fallback", "nothing_here", "dangling", "shadow", "add_days", "to_missing",
              "elsewhere", "tax", "upper", "count"]


# --- the tool and its request ----------------------------------------------------------------------------------------


def test_the_tool_is_registered_and_named_as_mnemiq_calls_it():
    """Registered as the other read tools are, under the name mnemiq calls, gated as `table_rules` is (`can_read` on
    Dataset), and handing its request to `reads.catalogue_read`. `tools.py` imports Superset's decorator, which is not
    importable here, so its source is read."""
    assert "catalogue_read" in EXTENSION_TOOLS and "catalogue_read" in reads.REQUESTS
    source = (Path(reads.__file__).parent / "tools.py").read_text()
    registered = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            [decorator] = node.decorator_list
            registered[node.name] = ({keyword.arg: keyword.value.value for keyword in decorator.keywords
                                      if keyword.arg != "description"}, ast.unparse(node.body[-1]))
    gate = {key: value for key, value in registered["table_rules"][0].items() if key != "name"}
    assert registered["catalogue_read"] == ({"name": "catalogue_read", **gate}, "return reads.catalogue_read(request)")


def test_the_kinds_their_widths_and_the_names_bound_are_mnemiqs():
    assert reads.CATALOGUE_KINDS == CATALOGUE_KINDS == {"functions": 1, "synonyms": 2, "qualified": 4,
                                                        "stored_virtual_columns": 3}
    assert reads.MAX_CALLED_NAMES == MAX_CALLED_NAMES == 100


def test_the_request_is_a_database_a_schema_and_a_kind_and_no_sql():
    assert reads.read("catalogue_read", REQUEST) == {**REQUEST, "after": None, "names": None, "calls": None}
    after = {**SYNONYMS, "after": ["alias", "function"]}
    assert reads.read("catalogue_read", after) == {**after, "calls": None}
    for bad in ("", "  ", 3, None, "x" * 256):
        assert refusal({**REQUEST, "schema": bad}) == {"refused": "request", "field": "schema"}
    for bad in ("tables", "FUNCTIONS", "", None, 1, "builtin_functions"):
        assert refusal({**REQUEST, "kind": bad}) == {"refused": "request", "field": "kind"}
    for bad in (0, "7", True, None):
        assert refusal({**REQUEST, "database_id": bad}) == {"refused": "request", "field": "database_id"}
    for bad in ("alias", [], [1], [None], ["a", "b", "c", "d", "e"], ["x" * (reads.MAX_ANSWER_BYTES + 1)], None):
        assert refusal({**REQUEST, "after": bad}) == {"refused": "request", "field": "after"}
    for field in ("database_id", "schema", "kind"):
        assert refusal({key: value for key, value in REQUEST.items() if key != field}) == {"refused": "request",
                                                                                        "field": field}
    assert refusal({**REQUEST, "sql": "SELECT 1 FROM DUAL"}) == {"refused": "request", "unknown": ["sql"]}
    assert refusal({}) == {"refused": "request", "field": "database_id"}


def test_the_names_are_a_bounded_list_of_short_texts():
    """At most `MAX_CALLED_NAMES` names, each once, each a name Oracle could store (at most 128 characters)."""
    many = [f"n{i}" for i in range(reads.MAX_CALLED_NAMES)]
    assert reads.read("catalogue_read", {**SYNONYMS, "names": [*many, "n0"]})["names"] == many
    for bad in ("add_days", [], [""], [" "], [1], [None], ["x" * 129], [*many, "one_more"], None):
        assert refusal({**SYNONYMS, "names": bad}) == {"refused": "request", "field": "names"}


def test_a_bad_request_is_answered_not_raised():
    assert reads.catalogue_read({**REQUEST, "kind": "tables"}) == {"refused": "request", "field": "kind"}


# --- the functions and the virtual columns: direct mode's statements --------------------------------------------------


def test_the_functions_and_virtual_columns_are_read_as_direct_mode_reads_them():
    """The functions a schema defines are what direct mode's `user_functions` reads of `ALL_OBJECTS` (a standalone
    function, an object type, an operator) and `ALL_PROCEDURES` (a package's member), word for word, the schema as Oracle stores it bound; the
    virtual columns what its `virtual_columns` reads of `ALL_TAB_COLS` where `VIRTUAL_COLUMN = 'YES'`, word for word:
    each table's and column's name as Oracle stores it, the table's what Superset's access check is asked by. Each
    answers what direct mode answers on the same dictionary."""
    tool, direct = (Dictionary(functions=[k for k, v in SHAPES.objects.items() if v == "FUNCTION"],
                               members=SHAPES.members, virtual=SHAPES.virtual) for _ in range(2))
    found = reads.catalogue_rows(tool, "functions", "SHOP")
    adapter = direct_mode(direct)
    assert [name for (name,) in found] == adapter.user_functions() == ["pkg_member", "tax"]
    [(sql, binds)] = tool.asked
    assert (sql, binds) == direct.asked[0] and binds == {"owner": "SHOP"}
    assert "FROM all_objects WHERE owner = :owner AND object_type IN ('FUNCTION', 'TYPE', 'OPERATOR')" in sql
    assert "FROM all_procedures WHERE owner = :owner AND object_type = 'PACKAGE'" in sql
    tool.asked.clear()
    direct.asked.clear()
    found = reads.catalogue_rows(tool, "stored_virtual_columns", "SHOP")
    assert found == sorted(adapter.virtual_columns())
    assert found == [("Lines", "COST", '"SHOP"."TAX"("ID")'), ("ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'),
                     ("ORDERS", "TOTAL", '"QTY"*"PRICE"')]
    [(sql, binds)], [(direct_sql, _)] = tool.asked, direct.asked
    assert sql == direct_sql and binds == {"owner": "SHOP"}
    assert "FROM all_tab_cols WHERE owner = :owner AND virtual_column = 'YES'" in sql


def test_a_virtual_column_is_answered_only_for_a_table_the_caller_may_read():
    """`readable` is asked of each table by its name as Oracle stores it, and a virtual column of a table it refuses is
    not answered: function names are, whatever the caller reads."""
    asked: list[str] = []

    def readable(stored: str) -> bool:
        asked.append(stored)
        return stored == "ORDERS"

    found = reads.catalogue_rows(SHAPES, "stored_virtual_columns", "SHOP", readable=readable)
    assert found == [("ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'), ("ORDERS", "TOTAL", '"QTY"*"PRICE"')]
    assert sorted(set(asked)) == ["Lines", "ORDERS"]


# --- the synonyms: by the names a statement calls ---------------------------------------------------------------------


def test_only_the_synonyms_of_the_names_asked_are_read_and_never_the_whole_view():
    """The candidates are the synonyms of the names asked, here or PUBLIC, found through `ALL_OBJECTS` by name folded as
    an unquoted call folds it, as direct mode's per-name answer finds them (`OracleAdapter.resolve_called_functions`);
    each chain is then followed a hop at a time by stored owner and name, `ALL_SYNONYMS` and `ALL_OBJECTS` asked of one
    object each. No statement reads `ALL_SYNONYMS` whole."""
    dictionary = Dictionary(**_shape_arguments())
    synonyms(dictionary, "add_days", "alias")
    statements = [sql for sql, _ in dictionary.asked]
    assert statements[0] == reads.CANDIDATES_SQL.format(names=":n0, :n1")
    assert dictionary.asked[0][1] == {"owner": "SHOP", "n0": "add_days", "n1": "alias"}
    assert all("all_synonyms" not in sql or "WHERE owner = :owner AND synonym_name = :name" in sql
               for sql in statements)
    assert reads.CANDIDATES_SQL == ("SELECT owner, object_name, lower(object_name) FROM all_objects "
                                    "WHERE object_type = 'SYNONYM' "
                                    "  AND owner IN (:owner, 'PUBLIC') AND lower(object_name) IN ({names})")
    assert reads.HOP_SQL == ("SELECT table_owner, table_name, db_link FROM all_synonyms "
                             "WHERE owner = :owner AND synonym_name = :name")
    assert reads.OBJECT_SQL.startswith("SELECT object_type FROM all_objects WHERE owner = :owner "
                                       "AND object_name = :name AND object_type IN (")
    for kind in ("TABLE", "VIEW", "SEQUENCE", "PROCEDURE", "FUNCTION", "PACKAGE", "TYPE", "OPERATOR",
                 "MATERIALIZED VIEW"):
        assert f"'{kind}'" in reads.OBJECT_SQL


def _shape_arguments() -> dict:
    return {"functions": [k for k, v in SHAPES.objects.items() if v == "FUNCTION"],
            "packages": [k for k, v in SHAPES.objects.items() if v == "PACKAGE"],
            "tables": [k for k, v in SHAPES.objects.items() if v == "TABLE"],
            "members": SHAPES.members,
            "synonyms": [(o, n, *target) for (o, n), target in SHAPES.synonyms.items()],
            "unlisted_synonyms": [(o, n, *target) for (o, n), target in SHAPES.unlisted_synonyms.items()],
            "unlisted_objects": list(SHAPES.unlisted_objects.items())}


def test_each_name_is_answered_as_oracle_resolves_it_or_refused():
    """A name the session schema holds a synonym of is followed from there, a name it holds nothing of from PUBLIC's,
    as Oracle resolves an unqualified call: an alias of a function, a chain through another schema, the PUBLIC
    fallback of a target the schema holds nothing of reach a function; a synonym over a database link, a chain ending
    at one, a cycle and a synonym of nothing are refused as unresolvable; a synonym of a table, a PUBLIC synonym of
    Oracle's own package, and a PUBLIC synonym the schema's own synonym of the same name hides reach nothing a call
    runs. A name no synonym of the schema or PUBLIC has is not answered."""
    assert synonyms(SHAPES, *EVERY_NAME) == {
        "alias": {"function"}, "chain_a": {"function"}, "chain_b": {"function"}, "fallback": {"function"},
        "nothing_here": {"function"}, "pub_udf": {"function"},
        "linked": {"link"}, "to_link": {"link"}, "pub_link": {"link"}, "loop_a": {"link"}, "loop_b": {"link"},
        "dangling": {"link"}, "add_days": {"link"}, "to_missing": {"link"},
    }


def test_a_chain_to_a_name_another_schema_lists_nothing_for_is_refused():
    """`SHOP.ADD_DAYS -> OTHER.HOP`, where the session's dictionary lists nothing for `OTHER.HOP` and Oracle resolves it
    to a function: a chain to a name in a schema other than the session user's that the dictionary lists nothing for
    is unresolvable, never read as reaching nothing. A chain listed to its end still resolves, and one ending at a
    table is not refused."""
    unlisted = Dictionary(functions=[("SHOP", "TAX")], synonyms=[("SHOP", "ADD_DAYS", "OTHER", "HOP", None)],
                        unlisted_synonyms=[("OTHER", "HOP", "THIRD", "UDF", None)],
                        unlisted_objects=[(("THIRD", "UDF"), "FUNCTION")])
    assert unlisted.oracle_reaches("add_days") == "function"
    assert synonyms(unlisted, "add_days") == {"add_days": {"link"}}
    shown = Dictionary(functions=[("SHOP", "TAX"), ("THIRD", "UDF")],
                       synonyms=[("SHOP", "ADD_DAYS", "OTHER", "HOP", None), ("OTHER", "HOP", "THIRD", "UDF", None)])
    assert synonyms(shown, "add_days") == {"add_days": {"function"}}
    table = Dictionary(tables=[("THIRD", "T")], synonyms=[("SHOP", "ADD_DAYS", "OTHER", "HOP", None),
                                                          ("OTHER", "HOP", "THIRD", "T", None)])
    assert synonyms(table, "add_days") == {}


def test_the_session_users_own_missing_object_falls_back_to_public_and_anothers_does_not():
    """In the session user's own schema a name missing is missing, and Oracle takes the PUBLIC synonym of it; a name in
    another schema the dictionary lists nothing for is unresolvable."""
    mine = Dictionary(functions=[("OTHER", "UDF")], synonyms=[("SHOP", "A", "SHOP", "MID", None),
                                                              ("PUBLIC", "MID", "OTHER", "UDF", None)])
    assert synonyms(mine, "a") == {"a": {"function"}}
    theirs = Dictionary(functions=[("OTHER", "UDF")], synonyms=[("SHOP", "A", "ELSE", "MID", None),
                                                                ("PUBLIC", "MID", "OTHER", "UDF", None)])
    assert synonyms(theirs, "a") == {"a": {"link"}}


def _random_dictionary(seed: int, *, unlist: bool) -> Dictionary:
    """A dictionary of a few dozen objects in four schemas, its synonyms here, elsewhere and PUBLIC, some over a link,
    some in cycles, some ending at a function, a package, a table or nothing; with `unlist`, some synonyms and objects
    of another schema left out of the session's views."""
    rng = random.Random(seed)
    owners = ["SHOP", "OTHER", "SYS"]
    names = [f"N{i}" for i in range(12)]
    objects = {}
    for _ in range(rng.randint(0, 10)):
        objects[(rng.choice(owners), rng.choice(names))] = rng.choice(["FUNCTION", "PACKAGE", "TABLE", "TYPE",
                                                                        "OPERATOR"])
    synonyms_made, unlisted_synonyms, unlisted_objects = [], [], []
    taken = set(objects)
    for _ in range(rng.randint(0, 22)):
        owner, name = rng.choice(owners + ["PUBLIC"]), rng.choice(names)
        if (owner, name) in taken:
            continue
        taken.add((owner, name))
        link = "FAR" if rng.random() < 0.1 else None
        target = (None if link and rng.random() < 0.5 else rng.choice(owners), rng.choice(names))
        row = (owner, name, *target, link)
        (unlisted_synonyms if unlist and owner == "OTHER" and rng.random() < 0.5 else synonyms_made).append(row)
    # Every target in another schema is something, listed or not.
    for target_owner, target, _link in [row[2:] for row in synonyms_made + unlisted_synonyms]:
        if target_owner in ("OTHER", "SYS") and (target_owner, target) not in taken:
            objects[(target_owner, target)] = rng.choice(["FUNCTION", "PACKAGE", "TABLE", "TYPE", "OPERATOR"])
            taken.add((target_owner, target))
    if unlist:
        for key in [key for key in objects if key[0] == "OTHER" and rng.random() < 0.5]:
            unlisted_objects.append((key, objects.pop(key)))
    return Dictionary(functions=[k for k, v in objects.items() if v == "FUNCTION"],
                      packages=[k for k, v in objects.items() if v == "PACKAGE"],
                      tables=[k for k, v in objects.items() if v == "TABLE"],
                      types=[k for k, v in objects.items() if v == "TYPE"],
                      operators=[k for k, v in objects.items() if v == "OPERATOR"],
                      synonyms=synonyms_made, unlisted_synonyms=unlisted_synonyms, unlisted_objects=unlisted_objects)


@pytest.mark.parametrize("seed", range(300))
def test_on_any_dictionary_no_call_oracle_runs_code_for_is_answered_as_reaching_nothing(seed):
    """Random dictionaries, some objects and synonyms of another schema left out of the session's views: every name a
    synonym
    resolves (the schema's own, else PUBLIC's) and an unqualified call of which Oracle resolves to code or a database
    link is answered as reaching a function or as unresolvable. (A name the schema holds an object of is the functions'
    to answer.)"""
    dictionary = _random_dictionary(seed, unlist=True)
    found = synonyms(dictionary, *[f"n{i}" for i in range(12)])
    for i in range(12):
        name = f"n{i}".upper()
        starts_at_a_synonym = ("SHOP", name) in dictionary.synonyms or (
            ("SHOP", name) not in dictionary.objects and ("PUBLIC", name) in dictionary.synonyms)
        if starts_at_a_synonym and dictionary.oracle_reaches(f"n{i}") in ("function", "link"):
            assert found.get(f"n{i}"), (f"n{i}", dictionary.oracle_reaches(f"n{i}"))


@pytest.mark.parametrize("seed", range(300))
def test_on_a_dictionary_the_session_sees_whole_each_name_is_answered_as_oracle_resolves_it(seed):
    """With everything listed, the answer is Oracle's: a function,
    unresolvable for a link or a name that resolves to nothing, and no row for data or nothing a call could reach."""
    dictionary = _random_dictionary(seed, unlist=False)
    found = synonyms(dictionary, *[f"n{i}" for i in range(12)])
    for i in range(12):
        name = f"n{i}"
        if name.upper() not in {n for o, n in dictionary.synonyms if o in ("SHOP", "PUBLIC")}:
            assert name not in found
            continue
        expected = {"function": {"function"}, "link": {"link"}, "unresolved": {"link"}, None: None}[
            dictionary.oracle_reaches(name)]
        assert found.get(name) == expected, (name, dictionary.oracle_reaches(name))


def test_oracles_own_schemas_are_read_only_where_a_public_synonym_is_followed():
    dictionary = Dictionary(**_shape_arguments())
    synonyms(dictionary, "alias", "chain_a")
    assert not any("all_users" in sql for sql, _ in dictionary.asked)
    synonyms(dictionary, "pub_udf", "dbms_output")
    assert sum("all_users" in sql for sql, _ in dictionary.asked) == 1


# --- the tool ---------------------------------------------------------------------------------------------------------


class Cursor:
    def __init__(self, database) -> None:
        self.database = database
        self.closed = False
        self._rows: list = []

    def execute(self, sql, binds=None) -> None:
        self.database.asked.append(("execute", sql, dict(binds or {})))
        if sql == reads.LOGIN_SQL:
            self._rows = [(self.database.login,)]
            return
        if isinstance(self.database.dictionary, Exception):
            raise self.database.dictionary
        self._rows = self.database.dictionary(sql, **(binds or {}))

    def fetchall(self):
        return list(self._rows)

    def close(self) -> None:
        self.closed = True


class Database:
    """A database as rc2's `Database` model offers what the tool reads, as `session_binding`'s tests stand it in: its
    `backend`, its dialect's `normalize_name`, its default catalog and `get_raw_connection`. `dictionary` answers the
    statements (an exception is raised by each), `login` is the session's USER, and `connect` an exception raised in
    place of a connection."""

    def __init__(self, asked: list, *, backend="oracle", dictionary=SHAPES, login="SHOP",
                 connect: Exception | None = None) -> None:
        self.id = 7
        self.backend = backend
        self.asked = asked
        self.dictionary = dictionary
        self.login = login
        self.connect = connect
        self.cursors: list[Cursor] = []

    def get_dialect(self):
        return SimpleNamespace(normalize_name=lambda name: name.lower() if name.isupper() else name)

    def get_default_catalog(self):
        return None

    @contextmanager
    def get_raw_connection(self, catalog=None, schema=None, nullpool=True, source=None):
        self.asked.append(("connect", catalog, schema))
        if self.connect is not None:
            raise self.connect
        yield SimpleNamespace(cursor=self._cursor)
        self.asked.append(("closed",))

    def _cursor(self) -> Cursor:
        cursor = Cursor(self)
        self.cursors.append(cursor)
        return cursor


class SecurityException(Exception):
    """rc2's `SupersetSecurityException`, stood in."""


def superset_catalogue(monkeypatch, *, databases: dict, readable=None) -> list:
    """Superset's lookups `catalogue_read` makes, stood in: `DatabaseDAO.find_by_id` answering the databases the caller
    may see (`databases`, by id; each a function of the shared record of what was asked, returning a `Database`), and
    the security manager's `raise_for_access`, which refuses a table `(name as Superset shows it, schema, catalog)` for
    which `readable` answers False (every table is readable where it is None), each asked recorded."""
    asked: list = []

    def find_by_id(database_id, *args, **options):
        asked.append(("database", database_id))
        found = databases.get(database_id)
        return found(asked) if callable(found) else found

    def raise_for_access(**options):
        table = options["table"]
        asked.append(("access", options["database"].id, (table.table, table.schema, table.catalog),
                      options.get("force_dataset_match")))
        if readable is not None and not readable(table.table):
            raise SecurityException("You need access to the following tables")

    def table(name, schema=None, catalog=None):
        return SimpleNamespace(table=name, schema=schema, catalog=catalog)

    modules = {"superset": {"security_manager": SimpleNamespace(raise_for_access=raise_for_access)},
               "superset.daos": {}, "superset.daos.database": {"DatabaseDAO": SimpleNamespace(find_by_id=find_by_id)},
               "superset.exceptions": {"SupersetSecurityException": SecurityException},
               "superset.sql": {}, "superset.sql.parse": {"Table": table}}
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    return asked


def test_each_kind_is_read_on_the_connection_execute_sql_opens_for_the_caller(monkeypatch):
    """The database's default catalog and the schema as Superset shows it (`normalize_name`), as `execute_sql` opens a
    connection for a statement sent with that schema; the session's login first, then the kind's statements, each with
    its binds; the cursor and the connection closed. The rows, and only the rows."""
    made: list = []
    asked = superset_catalogue(monkeypatch, databases={7: lambda record: made.append(Database(record)) or made[-1]})
    assert reads.catalogue_read(REQUEST) == {"rows": [["pkg_member"], ["tax"]], "more": False}
    assert asked[:3] == [("database", 7), ("connect", None, "shop"), ("execute", reads.LOGIN_SQL, {})]
    assert [entry for entry in asked[3:] if entry[0] == "execute"] == [("execute", reads.FUNCTIONS_SQL,
                                                                        {"owner": "SHOP"})]
    assert asked[-1] == ("closed",)
    assert [cursor.closed for cursor in made[0].cursors] == [True]
    assert reads.catalogue_read({**SYNONYMS, "names": ["add_days", "alias", "upper"]}) == {
        "rows": [["add_days", "link"], ["alias", "function"]], "more": False}


def test_a_dataset_only_caller_gets_the_virtual_columns_of_the_tables_they_hold_a_dataset_for(monkeypatch):
    """Each table is asked of Superset's own access check as `execute_sql` asks it of a table a statement reads
    (`raise_for_access` with `force_dataset_match`, rc2's strict scoping): by its name as Superset shows it, in the
    schema as Superset shows it and the database's default catalog. A caller granted the `orders` dataset alone gets
    its virtual columns and none of `Lines`; one with the database gets both; function and synonym names are answered
    to both alike."""
    asked = superset_catalogue(monkeypatch, databases={7: lambda record: Database(record)},
                               readable=lambda table: table == "orders")
    assert reads.catalogue_read({**REQUEST, "kind": "stored_virtual_columns"}) == {"rows": [
        ["ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'], ["ORDERS", "TOTAL", '"QTY"*"PRICE"']], "more": False}
    assert sorted({entry[2] for entry in asked if entry[0] == "access"}) == [("Lines", "shop", None),
                                                                            ("orders", "shop", None)]
    assert {entry[3] for entry in asked if entry[0] == "access"} == {True}
    assert reads.catalogue_read(REQUEST) == {"rows": [["pkg_member"], ["tax"]], "more": False}
    superset_catalogue(monkeypatch, databases={7: lambda record: Database(record)})
    assert len(reads.catalogue_read({**REQUEST, "kind": "stored_virtual_columns"})["rows"]) == 3


@pytest.mark.parametrize("login", ["APP", "shop", None])
def test_a_schema_the_session_does_not_log_in_as_is_refused_and_nothing_of_it_is_read(monkeypatch, login):
    """The tool reads only the catalogue of the schema the caller's session logs in as, the one Superset mode on Oracle
    holds every person's session to: asked for another, it answers `{"refused": "schema"}` and runs nothing else."""
    asked = superset_catalogue(monkeypatch, databases={7: lambda record: Database(record, login=login)})
    assert reads.catalogue_read(REQUEST) == {"refused": "schema"}
    assert [entry for entry in asked if entry[0] == "execute"] == [("execute", reads.LOGIN_SQL, {})]


def test_a_database_that_is_not_oracle_is_refused_and_nothing_is_run(monkeypatch):
    asked = superset_catalogue(monkeypatch, databases={7: lambda record: Database(record, backend="postgresql")})
    assert reads.catalogue_read(REQUEST) == {"refused": "backend"}
    assert asked == [("database", 7)]


def test_a_database_the_caller_cannot_see_is_not_found_and_nothing_is_run(monkeypatch):
    asked = superset_catalogue(monkeypatch, databases={})
    assert reads.catalogue_read(REQUEST) == {"not_found": "database"}
    assert asked == [("database", 7)]


@pytest.mark.parametrize(("request_", "field"), [({**REQUEST, "names": ["tax"]}, "names"),
                                                 ({**SYNONYMS, "names": None}, "names"),
                                                 ({key: value for key, value in SYNONYMS.items() if key != "names"},
                                                  "names"),
                                                 ({**REQUEST, "after": ["a", "b"]}, "after")],
                         ids=["names-for-functions", "no-names-for-synonyms", "names-left-out", "after-too-wide"])
def test_names_go_with_the_synonyms_alone_and_after_is_a_row_of_the_kind(monkeypatch, request_, field):
    asked = superset_catalogue(monkeypatch, databases={7: lambda record: Database(record)})
    assert reads.catalogue_read(request_) == {"refused": "request", "field": field}
    assert asked == []


class _NotText(Dictionary):
    def __call__(self, sql, **binds):
        return [(b"tax",)] if "all_procedures" in sql else super().__call__(sql, **binds)


@pytest.mark.parametrize("database", [
    {"connect": RuntimeError("ORA-01017: invalid credential or not authorized; logon denied")},
    {"dictionary": RuntimeError("ORA-00942: table or view does not exist")},
    {"dictionary": _NotText(functions=[("SHOP", "TAX")])},
], ids=["no-connection", "statement-failed", "a-value-not-text"])
def test_a_catalogue_that_cannot_be_read_answers_a_flag_and_no_message(monkeypatch, database):
    superset_catalogue(monkeypatch, databases={7: lambda record: Database(record, **database)})
    assert reads.catalogue_read(REQUEST) == {"unread": True}


def test_a_long_catalogue_is_answered_a_page_at_a_time_after_the_row_asked(monkeypatch):
    """Rows in order, as many as keep the answer within `MAX_ANSWER_BYTES`, and `more` while rows are left; asked
    `after` a row, the rows after it, each page read afresh. A row too large to send on its own is `too_large`."""
    names = [("SHOP", f"F{i:05d}" + "x" * 60) for i in range(2000)]
    superset_catalogue(monkeypatch, databases={7: lambda record: Database(record, dictionary=Dictionary(
        functions=names))})
    pages, after = [], None
    while True:
        answer = reads.catalogue_read({**REQUEST, **({"after": after} if after else {})})
        assert len(json.dumps(answer).encode()) <= reads.MAX_ANSWER_BYTES
        pages.append(answer["rows"])
        if not answer["more"]:
            break
        after = answer["rows"][-1]
    assert len(pages) > 2 and all(pages)
    assert [row for page in pages for row in page] == sorted([name.lower()] for _, name in names)
    wide = Dictionary(virtual=[("SHOP", "T", "C", "x" * reads.MAX_ANSWER_BYTES)])
    superset_catalogue(monkeypatch, databases={7: lambda record: Database(record, dictionary=wide)})
    assert reads.catalogue_read({**REQUEST, "kind": "stored_virtual_columns"}) == {"too_large": True}


def test_after_names_a_whole_row_of_the_kind():
    assert reads.catalogue_page([("a",), ("b",), ("c",)], ["a"]) == {"rows": [["b"], ["c"]], "more": False}
    assert reads.catalogue_page([("a",), ("b",)], ["b"]) == {"rows": [], "more": False}
    assert reads.catalogue_page([("t", "a", ""), ("t", "b", "x")], ["t", "a", ""]) == {"rows": [["t", "b", "x"]],
                                                                                       "more": False}


# --- a call carrying a qualifier --------------------------------------------------------------------------------------

QUALIFIED = {**REQUEST, "kind": "qualified", "calls": [["OTHER", "UPPER"], ["SYN", "MEMBER"]]}


def test_the_qualified_kind_takes_bounded_calls_of_two_or_three_parts_as_oracle_stores_them():
    assert reads.CATALOGUE_KINDS["qualified"] == 4
    assert reads.read("catalogue_read", QUALIFIED)["calls"] == [["OTHER", "UPPER"], ["SYN", "MEMBER"]]
    assert reads.read("catalogue_read", {**QUALIFIED, "calls": [["SYS", "DBMS_LOB", "SUBSTR"]]})["calls"] == [
        ["SYS", "DBMS_LOB", "SUBSTR"]]
    many = [[f"Q{i}", "N"] for i in range(reads.MAX_CALLED_NAMES)]
    assert reads.read("catalogue_read", {**QUALIFIED, "calls": [*many, ["Q0", "N"]]})["calls"] == many
    for bad in ([], [["OTHER"]], [["A", "B", "C", "D"]], [["", "UPPER"]], [[" ", "UPPER"]], [["x" * 129, "UPPER"]],
                [[1, "UPPER"]], "OTHER.UPPER", [*many, ["ONE", "MORE"]], None):
        assert refusal({**QUALIFIED, "calls": bad}) == {"refused": "request", "field": "calls"}


@pytest.mark.parametrize(("request_", "field"), [({**QUALIFIED, "names": ["upper"]}, "names"),
                                                 ({**REQUEST, "calls": [["OTHER", "UPPER"]]}, "calls"),
                                                 ({**SYNONYMS, "calls": [["OTHER", "UPPER"]]}, "calls"),
                                                 ({key: value for key, value in QUALIFIED.items() if key != "calls"},
                                                  "calls")],
                         ids=["names-for-qualified", "calls-for-functions", "calls-for-synonyms", "calls-left-out"])
def test_calls_go_with_the_qualified_kind_alone(monkeypatch, request_, field):
    asked = superset_catalogue(monkeypatch, databases={7: lambda record: Database(record)})
    assert reads.catalogue_read(request_) == {"refused": "request", "field": field}
    assert asked == []


def _qualified(dictionary, *calls, schema: str = "SHOP") -> dict[tuple[str, ...], str]:
    return {tuple(part for part in row[:3] if part): row[3]
            for row in reads.catalogue_rows(dictionary, "qualified", schema, calls=[list(call) for call in calls])}


def test_a_qualified_call_is_placed_by_its_qualifier_and_its_name():
    """The qualifier is read as Oracle reads it: an object of the session schema or PUBLIC's synonym of it (a package or
    an object type, whose member the call is), else a schema. A user's function, type or package member is `function`;
    every member of Oracle's own packages but those the allow-list names (`ORACLE_ALLOWED`), which are `placed`, and
    every function of its own schemas, is `oracle`; a call that cannot be followed (a link, a name another schema lists nothing for, a qualifier naming a
    table) is `link`; data, and a name nothing answers in the session's own schema, are `placed`. Three parts are a
    schema, its package or type and a member. Every call asked has its row."""
    from tests.test_qualified_calls import EXPECTED, _qualified_shapes

    calls = [tuple(part.upper() for part in name.split(".")) for name in EXPECTED]
    found = _qualified(_qualified_shapes(), *calls)
    assert {".".join(part.lower() for part in call): verdict for call, verdict in found.items()} == EXPECTED


def test_another_schemas_function_or_package_member_is_a_function_whatever_its_name():
    """`OTHER.UPPER` and `OTHER.ADD_DAYS`, another schema's functions named like a builtin and a sqlglot function, and a
    synonym of another schema's package with a member named like a builtin; another schema the session lists nothing of
    is unresolvable."""
    dictionary = Dictionary(functions=[("OTHER", "UPPER"), ("OTHER", "ADD_DAYS")], packages=[("OTHER", "PKG")],
                            synonyms=[("SHOP", "SYN", "OTHER", "PKG", None)])
    assert _qualified(dictionary, ("OTHER", "UPPER"), ("OTHER", "ADD_DAYS"), ("SYN", "UPPER")) == {
        ("OTHER", "UPPER"): "function", ("OTHER", "ADD_DAYS"): "function", ("SYN", "UPPER"): "function"}
    assert _qualified(Dictionary(), ("OTHER", "UPPER")) == {("OTHER", "UPPER"): "link"}


def test_a_synonym_of_another_schemas_type_or_operator_is_a_function():
    dictionary = Dictionary(types=[("OTHER", "SHAPE_TYP")], operators=[("OTHER", "SHAPE_OP")],
                            synonyms=[("SHOP", "DATE_ADD", "OTHER", "SHAPE_TYP", None),
                                      ("PUBLIC", "TO_DAYS", "OTHER", "SHAPE_OP", None)])
    assert synonyms(dictionary, "date_add", "to_days") == {"date_add": {"function"}, "to_days": {"function"}}


def test_the_functions_kind_counts_the_schemas_own_types_and_operators():
    """An object type's constructor and an operator answer an unqualified call of their name (measured on Oracle Free:
    a type `DATE_ADD` and an operator `TO_DAYS`), so they are read with the schema's functions."""
    assert "object_type IN ('FUNCTION', 'TYPE', 'OPERATOR')" in reads.FUNCTIONS_SQL


def test_the_tool_answers_a_qualified_read(monkeypatch):
    from tests.test_qualified_calls import _qualified_shapes

    superset_catalogue(monkeypatch, databases={7: lambda record: Database(record, dictionary=_qualified_shapes())})
    assert reads.catalogue_read({**QUALIFIED, "calls": [["OTHER", "UPPER"], ["DBMS_LOB", "SUBSTR"],
                                                        ["SYS", "DBMS_LOB", "SUBSTR"]]}) == {
        "rows": [["DBMS_LOB", "SUBSTR", "", "placed"], ["OTHER", "UPPER", "", "function"],
                 ["SYS", "DBMS_LOB", "SUBSTR", "placed"]], "more": False}


def test_a_synonym_named_with_a_capital_sigma_is_answered_by_oracles_lower_case_of_its_name():
    """Oracle's `lower(object_name)` of a synonym \u0391\u03a3_T is \u03b1\u03c3_t, where Python writes a final sigma
    (measured on Oracle Free 23): the row names the name asked, as `catalogue_read` reads it."""
    dictionary = Dictionary(types=[("OTHER", "\u0391\u03a3_T")],
                            synonyms=[("SHOP", "\u0391\u03a3_T", "OTHER", "\u0391\u03a3_T", None)])
    assert synonyms(dictionary, "\u03b1\u03c3_t") == {"\u03b1\u03c3_t": {"function"}}

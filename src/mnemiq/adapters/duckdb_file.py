"""What mnemiq reads of a DuckDB file served as a source.

A view or a macro kept in a DuckDB file runs on mnemiq's own connection, as mnemiq, so whoever can change the file decides
what runs there. mnemiq reads the file's plain tables alone unless the operator trusts the file (`SourceSpec.trust_views`):
`PlainTables` holds the names of what else the file keeps, read as the file is attached. The listings leave those names
out, and a statement that uses one is refused before DuckDB is given it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

import duckdb
import sqlglot
from sqlglot import exp

from mnemiq.adapters.base import OutsideTheSource
from mnemiq.sql.identifiers import ascii_lower

OUTSIDE_THE_FILE = (
    "This query, or a table it uses, needs more than the DuckDB file holds: another file, an address or a DuckDB "
    "extension. mnemiq uses none of these for a DuckDB file unless its operator trusts the file: \"trust_views\": true in "
    "the source's entry of the manifest. Or whoever keeps the file can keep what is needed in a plain table.")
NOT_A_PLAIN_TABLE = (
    "This query uses a view or a macro the DuckDB file keeps, a table that may call one, or a list of what the file "
    "keeps. mnemiq reads a DuckDB file's plain tables and nothing else of it, unless its operator trusts the file: "
    "\"trust_views\": true in the source's entry of the manifest. Or whoever keeps the file can keep the result in a plain "
    "table. After either, run mnemiq enrich and mnemiq build again.")
A_WITH_SO_NAMED = (
    "A WITH of this query is named {names}, and so is a view or a table of the DuckDB file that mnemiq does not read, or one "
    "of DuckDB's own lists: mnemiq cannot tell which of the two is read. Give the WITH another name.")
# The table functions a statement on such a file may call: each works on what it is given, and on nothing else.
MAY_BE_CALLED = frozenset("generate_series json_each json_tree range repeat repeat_row summary unnest".split())
# DuckDB's functions that read or plan a query they are given as a text, whose names no reader of the statement sees.
TAKE_A_QUERY = frozenset({"json_execute_serialized_sql", "json_serialize_plan", "query", "query_table"})
_IN_THE_FILE = "system.main.lower(database_name) = system.main.lower($catalog)"
_NOT_PLAIN = f"""SELECT 'view', schema_name, view_name FROM system.main.duckdb_views() WHERE NOT internal AND {_IN_THE_FILE}
UNION ALL SELECT 'macro', schema_name, function_name FROM system.main.duckdb_functions() WHERE NOT internal AND {_IN_THE_FILE}"""
# The file's tables with their texts, and what DuckDB runs an expression of as a table is read or written: a default or a
# generated column, a check, an index. Not from `duckdb_constraints()`, which binds the checks it lists.
_TABLES = f"SELECT schema_name, table_name, check_constraint_count > 0, sql FROM system.main.duckdb_tables() WHERE {_IN_THE_FILE}"
_COLUMNS = f"SELECT schema_name, table_name FROM system.main.duckdb_columns() WHERE column_default IS NOT NULL AND {_IN_THE_FILE}"
_INDEXES = f"SELECT schema_name, table_name, sql FROM system.main.duckdb_indexes() WHERE {_IN_THE_FILE}"
# A word of a statement, up to a comment after it: a name in quotes whole.
_A_WORD = re.compile(r'"(?:[^"]|"")*"|(?:(?!/\*|--)[^ \t\r\n])*')
# DuckDB's own functions and lists; a function that reads one of the lists is a macro of DuckDB's whose text names it. And the
# words it reserves, but for DEFAULT, which an UPDATE may set a column to.
_OWN = """SELECT 'function', function_name FROM system.main.duckdb_functions() WHERE internal
UNION ALL SELECT 'reads a list', function_name FROM system.main.duckdb_functions()
    WHERE internal AND system.main.contains(macro_definition, 'duckdb_')
UNION ALL SELECT 'reserved', keyword_name FROM system.main.duckdb_keywords() WHERE keyword_category = 'reserved' AND keyword_name <> 'default'
UNION ALL SELECT 'list', view_name FROM system.main.duckdb_views() WHERE internal"""


class MacroNamedAsDuckDBs(ValueError):
    """A DuckDB file that is not trusted keeps, in the schema in use or in `main`, a macro under the name of one of DuckDB's
    own functions, which DuckDB then calls in place of its own, in mnemiq's statements too, and also where a statement does
    not spell it. Its message names the macro. One in another schema is called by that schema's name alone, and refuses the
    statement that does."""


def _holds(text: str, names: Iterable[str]) -> bool:
    """Whether `text` holds one of `names` anywhere, in a string or a comment too, in any letter case, as it is or with its
    quote marks doubled. One that begins or ends in a letter, a digit or `_` has none of these beside it there."""
    forms = {form for name in names for form in (name, name.replace('"', '""'))}
    return any(re.search((r"(?<!\w)" if re.match(r"\w", form) else "") + re.escape(form)
                         + (r"(?!\w)" if re.search(r"\w\Z", form) else ""), text, re.IGNORECASE) for form in forms)


def _calls(words: str, names: Iterable[str], after: str = r"(?<!\w)") -> bool:
    """Whether a statement's `words` (`_words`) call one of `names`, quoted or not, in any letter case: the name before a bracket, which a column
    of that name does not have. One that is no word, as an operator is not, is looked for anywhere. `after` is what stands
    before the name, the start of a word unless given."""
    forms = [re.sub('"', '"{1,2}', re.escape(name)) for name in names]
    return any(re.search(rf'{after}"?{form}"?\s*\(', words, re.IGNORECASE)
               or not re.search(r"\w", form) and re.search(form, words) for form in forms)


def _words(sql: str) -> str:
    """`sql` as DuckDB splits it into words, without its strings and comments, a space between each two, and a comma after
    the table an INSERT writes: the bracket after that name holds its columns, and calls no function of the name."""
    written = sql.encode()  # the places DuckDB gives are of bytes
    tokens = duckdb.tokenize(sql)
    ends = [at for at, _ in tokens[1:]] + [len(written)]
    words = [_A_WORD.match(written[at:end].decode(errors="replace").strip(" \t\r\n"))[0]
             for (at, kind), end in zip(tokens, ends, strict=True) if kind != duckdb.token_type.string_const]
    for at in range(1, len(words)):
        # Right after one of these `into` is the keyword; elsewhere it can be a column's name.
        if words[at].lower() == "into" and words[at - 1].lower() in ("insert", "replace", "ignore"):
            after = at + 2
            while words[after:after + 1] == ["."]:
                after += 2
            words.insert(after, ",")
    return " ".join(words)


def _nodes(tree) -> Iterable[dict]:
    todo = [tree]
    while todo:
        node = todo.pop()
        todo += node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
        if isinstance(node, dict):
            yield node


class PlainTables:
    """What the DuckDB file attached as `catalog`, its schema `table_schema` in use, keeps besides its plain tables:
    `left_out`, by schema and name as DuckDB folds them, its views and the tables that may call one of its macros, or
    plan a query of their own, as they are read or written; and `named`, these and the macros as a person reads them.

    Names alone, from DuckDB's own lists: what a view or a macro says is not read, since what it runs cannot be told from
    it. A file that keeps no view and no macro is held to nothing here (`named` is empty). True for as long as the file is
    attached, since DuckDB keeps the catalogue it read then, but for what a statement sent through mnemiq changes: `after`
    is the last such statement (`DuckDBAdapter._kept`)."""

    def __init__(self, cursor, catalog: str, table_schema: str, after: object | None = None) -> None:
        self._catalog, self._schema, self.after = ascii_lower(catalog), ascii_lower(table_schema), after
        given = {"catalog": catalog}
        kept = cursor.execute(_NOT_PLAIN, given).fetchall()
        views = {(ascii_lower(schema), ascii_lower(name)) for kind, schema, name in kept if kind == "view"}
        macros = {(ascii_lower(schema), ascii_lower(name)): f"{schema}.{name}" for kind, schema, name in kept if kind == "macro"}
        self.left_out, self.named = frozenset(views), []
        if not kept:
            return
        own = {(kind, ascii_lower(name)) for kind, name in cursor.execute(_OWN).fetchall()}
        named_so = {macro for macro in macros if ("function", macro[1]) in own}
        if taken := sorted(macros[macro] for macro in named_so if macro[0] in (self._schema, "main")):
            raise MacroNamedAsDuckDBs(
                f"the DuckDB file keeps a macro named as one of DuckDB's own functions, which DuckDB would call in its place: "
                f"{', '.join(taken)}. Rename or drop it in the file")
        self._lists = frozenset(name for kind, name in own if kind == "list")
        self._macros = TAKE_A_QUERY | {name for kind, name in own if kind == "reads a list"} | {
            name for schema, name in macros if (schema, name) not in named_so}
        self._by_schema, self._reserved = named_so, {name for kind, name in own if kind == "reserved"}
        # A table's text is searched whole and not read: a name found where it calls nothing leaves the table out too.
        runs = {(ascii_lower(schema), ascii_lower(name)) for schema, name in cursor.execute(_COLUMNS, given).fetchall()}
        tables = [((ascii_lower(schema), ascii_lower(name)), checked, text)
                  for schema, name, checked, text in cursor.execute(_TABLES, given).fetchall()]
        texts = [(table, text) for table, checked, text in tables if checked or table in runs] + [
            ((ascii_lower(schema), ascii_lower(name)), text) for schema, name, text in cursor.execute(_INDEXES, given).fetchall()]
        called = {"json_serialize_plan"} | {name for _, name in macros}
        self.left_out |= {table for table, text in texts if text is None or _holds(text, called)}
        self._plain = {table for table, _, _ in tables} - self.left_out
        self.named = sorted(".".join(relation) for relation in self.left_out) + sorted(f"{name}()" for name in macros.values())

    def leaves_out(self, schema: str, name: str) -> bool:
        return (ascii_lower(schema), ascii_lower(name)) in self.left_out

    def _reads(self, schema: str, name: str) -> bool:
        """Whether a relation a statement names is one that is left out, or a list DuckDB keeps, as DuckDB finds it: a bare
        name in the schema in use, and in `main` where that has none. A schema of the catalog's name may be either."""
        schema, name = ascii_lower(schema or ""), ascii_lower(name)
        places = [schema] if schema else []
        if schema in ("", self._catalog):
            places += [self._schema, "main"]
        for at in places:
            if (at, name) in self.left_out or (at, name) in self._plain:
                return (at, name) in self.left_out
        return name in self._lists

    def refusal(self, cursor, sql: str) -> OutsideTheSource | None:
        """Why `sql`, a statement on the file, is not sent, where it uses what is not a plain table of it; None where it
        does not. What DuckDB cannot parse raises DuckDB's own error, as DuckDB would be sent it.

        A SELECT is read by DuckDB's own parser; a write, which that does not write out, by sqlglot, as the write was
        decided, for the relations it names, and by DuckDB's own tokens for the macros it calls. Any other statement is
        refused, one that cannot be read, and a write that sqlglot is seen to read otherwise than DuckDB (`_is_no_name`).
        A WITH of the name of a view, or of a list, is refused too, as it is not told from it: that one another name mends."""
        if not self.named:
            return None
        whole, sql = sql, sql.removeprefix("EXPLAIN ")
        tree = json.loads(cursor.execute("SELECT system.main.json_serialize_sql(?)", [sql]).fetchone()[0])
        if tree.get("error_type") == "parser":
            cursor.extract_statements(whole)  # raises what DuckDB says of the text as it was sent
        if not tree["error"]:
            nodes = list(_nodes(tree))
            uses = any(self._calls_one(node) for node in nodes)
            relations = [(node.get("schema_name") or "", name) for node in nodes if (name := node.get("table_name"))]
            withs = [entry["key"] for node in nodes if isinstance(node.get("cte_map"), dict) for entry in node["cte_map"]["map"]]
        else:
            try:
                trees = sqlglot.parse(sql, read="duckdb")
            except sqlglot.errors.SqlglotError:
                trees = []
            if len(trees) != 1 or not isinstance(trees[0], (exp.Insert, exp.Update, exp.Delete, exp.Merge)):
                return OutsideTheSource(NOT_A_PLAIN_TABLE)
            tables, words = list(trees[0].find_all(exp.Table)), _words(sql)
            # A word with a character that is not printed DuckDB may read as two, as at a space, and sqlglot as one.
            # What a DESCRIBE or a SUMMARIZE in a write names sqlglot may take for a string, or for a word of its own.
            uses = (not words.isprintable() or _calls(words, self._macros)
                    or _calls(words, {name for _, name in self._by_schema}, after=r"\.\s*")
                    or any(not isinstance(table.this, exp.Identifier) for table in tables)
                    or trees[0].find(exp.Describe, exp.Summarize) is not None
                    or any(map(self._is_no_name, trees[0].find_all(exp.Identifier))))
            relations = [(table.db, table.name) for table in tables]
            withs = [cte.alias for cte in trees[0].find_all(exp.CTE)]
        used = {(schema, ascii_lower(name)) for schema, name in relations if self._reads(schema, name)}
        if not uses and not used:
            return None
        named = {name for name in withs if ("", ascii_lower(name)) in used}
        if uses or used - {("", ascii_lower(name)) for name in named}:
            return OutsideTheSource(NOT_A_PLAIN_TABLE)
        return OutsideTheSource(A_WITH_SO_NAMED.format(names=", ".join(map(repr, sorted(named)))), repairable=True)

    def _is_no_name(self, name: exp.Identifier) -> bool:
        """Whether sqlglot took for a name a word DuckDB reserves, which DuckDB takes for one only in quotes, after a dot or
        after AS. It then read the statement otherwise than DuckDB does: `(TABLE v)` as a table named TABLE. Not the field
        of a struct, `{'from': 1}`, whose quotes sqlglot does not keep."""
        return (name.arg_key == "this" and not name.quoted and ascii_lower(name.name) in self._reserved
                and not isinstance(name.parent, exp.PropertyEQ)
                and not (name.parent.args.get("table") or name.parent.args.get("db")))

    def _calls_one(self, node: dict) -> bool:
        """Whether a node of DuckDB's tree lists what DuckDB keeps (`SHOW TABLES`), or calls a macro of the file or, as a
        table, a function but those of `MAY_BE_CALLED`."""
        if node.get("type") == "SHOW_REF" and node.get("table_name"):
            return True
        if node.get("type") == "TABLE_FUNCTION" and ascii_lower(node["function"].get("function_name", "")) not in MAY_BE_CALLED:
            return True
        name = ascii_lower(node.get("function_name") or "")
        return name in self._macros or (ascii_lower(node.get("schema") or ""), name) in self._by_schema

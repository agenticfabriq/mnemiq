"""The statements that read what a PostgreSQL database runs of its own: its functions by name, its builtins, the
functions an unqualified call reaches, its virtual columns, and the operators, casts, domain checks, types and operator
families it runs that are not trusted.

Both ways mnemiq decides a statement as PostgreSQL run them: the direct adapter (`PostgresAdapter`), whole, on its own
connection, and Superset mode, a page at a time, through Superset's `execute_sql` (`mnemiq.superset.pg_catalog`). So
each reads `pg_catalog` alone, and Superset mode's touch nothing Superset refuses on a PostgreSQL database
(`DISALLOWED_SQL_TABLES` and `DISALLOWED_SQL_FUNCTIONS` in `superset/config.py`), `pg_roles` and `pg_authid` among them.
The two differ in the schemas an unqualified name reaches, the schemas a statement's tables are read in, and how they
ask whether a role is a superuser (`function_statements`): the direct adapter reads the role's `rolsuper` from
`pg_roles` (`rolsuper`), and Superset mode, which may not, asks `pg_has_role`
(`holds_the_bootstrap_superusers_privileges`).

Every function, operator and type these statements name is named with its schema, `pg_catalog`, so none of them is
resolved on the session's search path, where a role could put an exact match of its own: measured on PostgreSQL 16, an
ordinary role's `public.left(name, integer)` took `left(n.nspname, 8)` from `pg_catalog`'s `left(text, integer)`, and
the statement then listed none of the role's functions. What is left as written, and why, is `mnemiq.adapters.pg_keys`'
to say: it holds the rule for every catalogue statement.

What PostgreSQL itself made is told from what was made later by its oid, not by its schema (`made_later`): a superuser
can add a function or an operator to `pg_catalog`, and one added there is read as any other is.

A function is reached by its name, which a statement spells, and the decider reads the names a statement calls off the
statement itself (`mnemiq.sql.functions.called_names`). An operator, a cast, a domain's check, a type's own functions
and an operator family's are reached by no name: PostgreSQL runs the operator a symbol resolves to, the cast a value's
types call for, an implicit one included, the check of the domain a value is cast to, a type's input, output and
planner functions as a value of it is read, compared or estimated, and an operator family's support functions as a
value of its type is sorted or indexed; and it resolves an operator as it resolves a function, an exact match of the
argument types first, so a user's `+ (integer, numeric)` on the search path takes `id + 1.5` from `pg_catalog`'s
`+ (numeric, numeric)`. Which of them is trusted is `unnamed_user_code`'s to say.

Nothing here imports `mnemiq.superset`, so the direct path reads it without it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from mnemiq.adapters.pg_keys import (
    EQ, GT, NE, SCHEMA_PLACEHOLDER, CatalogueStatement, oid_constant, pg_catalog_operator, quoted)

GE = pg_catalog_operator(">=")

# The oid PostgreSQL gives the first object made after `initdb` made the cluster (`FirstNormalObjectId`): everything
# `initdb` made, in `pg_catalog`, `information_schema` and the languages it installs, has a lower one, and a server
# running normally gives nothing made later a lower one, its counter starting there and wrapping back to it. A
# database made later is a copy of a template, and keeps the oids it was made with. Measured on PostgreSQL 16: a fresh
# database holds no function, operator, type, cast, operator family or schema at or above it.
FIRST_NORMAL_OID = 16384


def made_later(oid: str) -> str:
    """Whether the object of oid `oid` (an expression of type oid) was made after `initdb` made the cluster, as SQL."""
    return f"{oid} {GE} {oid_constant(FIRST_NORMAL_OID)}"


_CONCATENATED = pg_catalog_operator("||")


def _text(*parts: str) -> str:
    """`parts` (SQL: literals written quoted, and expressions) one after another as one text, as SQL: each cast to
    text and joined by `pg_catalog`'s `||` over two texts, an exact match of its argument types. Not `concat`, which
    takes values of any type, so that no call of it is an exact match, and an overload taking the parts' own types
    would take it. Each part is text already, or of a type pg_cast holds a cast to text for (a name): a CAST of any
    other type runs a cast a superuser may add to pg_cast, so an oid is given as `_oid_text` writes it."""
    return "(" + f" {_CONCATENATED} ".join(f"CAST({part} AS pg_catalog.text)" for part in parts) + ")"


def _oid_text(oid: str) -> str:
    """The oid `oid` (an expression of type oid) as text, as SQL: written by its type's output function and read as
    text by text's input function, two exact calls. pg_cast holds no cast from oid to text, so a CAST of an oid to
    text would run one a superuser made (measured on PostgreSQL 16: `CREATE CAST (oid AS text)` through
    `pg_get_functiondef`'s code turned each oid into a function's definition)."""
    return f"pg_catalog.textin(pg_catalog.oidout({oid}))"


def _type(oid: str) -> str:
    """The name of the type of oid `oid` (an expression of type oid), as SQL: `pg_catalog`'s `format_type(oid,
    integer)`, its type modifier an integer NULL, so the call is an exact match of its argument types; a bare NULL is
    of no type, and an overload taking text there would take it."""
    return f"pg_catalog.format_type({oid}, CAST(NULL AS integer))"


# The schema an unqualified name reaches in Superset mode, and the one its statements' tables are read in: the
# configured schema, the one Superset sets the search path to. PostgreSQL looks in `pg_catalog` before it.
CONFIGURED_SCHEMA = f"n.nspname {EQ} {SCHEMA_PLACEHOLDER}"
# The schemas an unqualified name reaches on a connection of the direct adapter's own: each on its search path, as
# `current_schemas(false)` lists them, `information_schema` too where the path names it. It leaves out `pg_catalog` and
# the temporary schema where the path does not name them: PostgreSQL searches the temporary schema for no function or
# operator, and the statements below add `pg_catalog` where they read a name it holds (`_reached_or_pg_catalog`). What
# PostgreSQL itself made in any of them is told by its oid (`made_later`), never by its schema.
ON_SEARCH_PATH = f"n.nspname {EQ} ANY (pg_catalog.current_schemas(false))"
# The relations whose virtual columns the direct adapter reads, whose statements may read a table of any schema: every
# relation made after `initdb` made the cluster, in any schema; PostgreSQL's own have none.
LATER_RELATIONS = made_later("c.oid")

# A function's name lowered by `pg_catalog`'s `lower(text)`, given text: a name is of type name, and no builtin lowers
# one.
_FUNCTION_NAME = "pg_catalog.lower(CAST(p.proname AS pg_catalog.text))"
_FUNCTIONS = (f"SELECT DISTINCT {_FUNCTION_NAME} AS function_name FROM pg_catalog.pg_proc AS p "
              f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} p.pronamespace")


def _reached_or_pg_catalog(reached: str) -> str:
    """A schema an unqualified name reaches: one `reached` names, or `pg_catalog`, which PostgreSQL searches whether or
    not the path names it."""
    return f"(({reached}) OR n.nspname {EQ} 'pg_catalog')"


# The fixed oids `pg_depend` names a catalogue by (PostgreSQL's own, the same in every release): a domain's check is a
# row of `pg_constraint`, and what it runs is a row of `pg_proc` or of `pg_operator`.
_PG_PROC, _PG_OPERATOR, _PG_CONSTRAINT, _PG_TYPE = 1255, 2617, 2606, 1247
# The fixed oids of the languages `initdb` makes for compiled code: `internal`, a function built into the server, and
# `c`, one loaded from a library. Read by oid, as a language's name can be given to another.
_INTERNAL, _C = 12, 13
# What a function made later may depend on, besides functions and operators, that is read on its own here or runs
# nothing: a type, whose own functions the types below are read for and whose domain's check the domains are; a cast,
# whose function the casts are read for; a schema; a collation; and the extension the function belongs to.
_READ_ON_ITS_OWN = {"pg_type": _PG_TYPE, "pg_cast": 2605, "pg_namespace": 2615, "pg_collation": 3456,
                    "pg_extension": 3079}

# The first PostgreSQL release whose catalogue holds every column these statements read, as `server_version_num`
# writes it: release 14 added `pg_proc.prosqlbody` and `pg_type.typsubscript`. A server on an earlier release fails
# the unnamed-code read, so a source on one is declined saying the release it needs.
MINIMUM_RELEASE = 140000
# The direct adapter's read of the release its server runs, as a number and in words.
SERVER_RELEASE = ("SELECT pg_catalog.current_setting('server_version_num') AS server_version_num, "
                  "pg_catalog.current_setting('server_version') AS server_version")
# Superset mode's, which may not ask the server its release: Superset refuses a statement calling `current_setting`,
# `version` or reading `pg_settings` on a PostgreSQL database. So it asks the catalogue for the columns release 14
# added, by the fixed oids of their tables: one row for each the server lacks, none on release 14 or later.
_ADDED_IN_14 = (("pg_proc.prosqlbody", _PG_PROC, "prosqlbody"), ("pg_type.typsubscript", _PG_TYPE, "typsubscript"))
# The outer WHERE holds no condition of its own: a page after the first ANDs its continuation onto it.
RELEASE_COLUMNS_MISSING = CatalogueStatement(
    "SELECT m.missing FROM (" + " UNION ALL ".join(
        f"SELECT {quoted(named)} AS missing WHERE NOT EXISTS (SELECT 1 FROM pg_catalog.pg_attribute AS a WHERE "
        f"a.attrelid {EQ} CAST({relation} AS pg_catalog.oid) AND a.attname {EQ} {quoted(column)} AND NOT a.attisdropped)"
        for named, relation, column in _ADDED_IN_14) + ") AS m WHERE TRUE", ("m.missing",), (0,))


def rolsuper(role: str) -> str:
    """Whether the role `role` (an expression giving a role's oid) is a superuser, as SQL: its `rolsuper`, read from
    `pg_roles`, the direct adapter's test. Never NULL: a role `pg_roles` does not show is no superuser here."""
    return f"EXISTS (SELECT 1 FROM pg_catalog.pg_roles AS su WHERE su.oid {EQ} {role} AND su.rolsuper)"


def holds_the_bootstrap_superusers_privileges(role: str) -> str:
    """Whether the role `role` (an expression giving a role's oid) holds the privileges of the bootstrap superuser, the
    role of oid 10 that `initdb` makes, as SQL: Superset mode's superuser test, since Superset refuses a statement on a
    PostgreSQL database that reads `pg_roles` or `pg_authid`, the only places `rolsuper` is read from. PostgreSQL holds
    a superuser to hold every role's privileges, and any other role to hold that one's where it is a member of it,
    directly or through other roles, inheriting them at each step. This test trusts each such role as a superuser: one
    a superuser made such a member, and one that is a member of such a member, whoever made it so -- a role with
    CREATEROLE holds ADMIN on each role it creates, so once a superuser makes one of those a member of the bootstrap
    superuser, its creator can make itself a member of it. Measured on PostgreSQL 16: true for the bootstrap superuser,
    for a second superuser, for a member a superuser made, and for the creator that made itself a member of that member;
    false for an ordinary role with CREATE on the database and `pg_read_all_data`, for one with CREATEROLE, for the
    database's owner, for every predefined role, and for a member that does not inherit its privileges."""
    return f"pg_catalog.pg_has_role({role}, CAST(10 AS pg_catalog.oid), 'USAGE')"


# PostgreSQL's own functions that run a statement given as text, or read the rows of a relation named by an argument
# (and so run what a view, a row policy or an index expression over it runs), by name and argument types, among those
# `initdb` made in `pg_catalog`. Not trusted wherever the test below meets them, though `initdb` made them: a domain's
# check, an argument default, or an operator's function or estimator calling one runs whatever statement or relation
# it is given. Surveyed on PostgreSQL 16 among `pg_catalog`'s functions by argument types, argument names and result
# (text, refcursor, regclass, name; query, sql, cursor; xml, record, sets), each read against PostgreSQL's source: the
# XML exports run a query through SPI or read a table, a schema, a database or a cursor; `ts_stat` and the two-argument
# `ts_rewrite` run a query through SPI; and the BRIN summarizers read a table's rows into its index, evaluating the
# index's expressions. The rest read catalogue metadata or a sequence.
STATEMENT_OR_RELATION_READERS = (
    ("query_to_xml", "text, boolean, boolean, text"), ("query_to_xmlschema", "text, boolean, boolean, text"),
    ("query_to_xml_and_xmlschema", "text, boolean, boolean, text"),
    ("cursor_to_xml", "refcursor, integer, boolean, boolean, text"),
    ("cursor_to_xmlschema", "refcursor, boolean, boolean, text"),
    ("table_to_xml", "regclass, boolean, boolean, text"), ("table_to_xmlschema", "regclass, boolean, boolean, text"),
    ("table_to_xml_and_xmlschema", "regclass, boolean, boolean, text"),
    ("schema_to_xml", "name, boolean, boolean, text"), ("schema_to_xmlschema", "name, boolean, boolean, text"),
    ("schema_to_xml_and_xmlschema", "name, boolean, boolean, text"),
    ("database_to_xml", "boolean, boolean, text"), ("database_to_xmlschema", "boolean, boolean, text"),
    ("database_to_xml_and_xmlschema", "boolean, boolean, text"),
    ("ts_stat", "text"), ("ts_stat", "text, text"), ("ts_rewrite", "tsquery, text"),
    ("brin_summarize_new_values", "regclass"), ("brin_summarize_range", "regclass, bigint"))
# The fixed oid of `pg_catalog`.
_PG_CATALOG = 11
# The fixed oids of the types the readers take, PostgreSQL's own, the same in every release. A reader is matched by its
# argument types' oids, never by their names as PostgreSQL writes them, which name a type's schema where another type of
# the same name comes before it on the search path (`pg_catalog.text`).
TYPE_OIDS = {"bigint": 20, "boolean": 16, "integer": 23, "name": 19, "refcursor": 1790, "regclass": 2205, "text": 25,
             "tsquery": 3615}


def _initdb_reader(p: str) -> str:
    """Whether the function `p` (an alias of `pg_proc`) is one of `STATEMENT_OR_RELATION_READERS`, as SQL."""
    return (f"{p}.pronamespace {EQ} {oid_constant(_PG_CATALOG)} AND NOT {made_later(p + '.oid')} AND ("
            + " OR ".join(f"({p}.proname {EQ} '{name}' AND {p}.proargtypes {EQ} CAST("
                          f"'{' '.join(str(TYPE_OIDS[a]) for a in args.split(', '))}' AS pg_catalog.oidvector))"
                          for name, args in STATEMENT_OR_RELATION_READERS) + ")")


# The readers, and every function written in `internal` that runs one's code under a name of its own: such a function
# names the server's code it runs in `prosrc`, which PostgreSQL accepts only where the server has code of exactly that
# name, so a superuser's `qx(...) LANGUAGE internal AS 'query_to_xml'` runs query_to_xml, in whatever schema, at
# whatever oid. The readers `initdb` made are read once, as `ir`, which the planner counts as the few rows it is, and
# the functions sharing their source are a join on it: read as one join of `pg_proc` on itself, the planner counted
# hundreds of rows where there are nineteen, and every test reading the readers after it cost that much more.
_READERS = (
    f"WITH ir(oid, src) AS MATERIALIZED (SELECT p.oid, p.prosrc FROM pg_catalog.pg_proc AS p WHERE "
    f"{_initdb_reader('p')}) SELECT ir.oid FROM ir UNION SELECT p.oid FROM ir JOIN pg_catalog.pg_proc AS p "
    f"ON p.prosrc {EQ} ir.src AND p.prolang {EQ} {oid_constant(_INTERNAL)}")


def _calls_a_reader(tree: str) -> str:
    """A join of `readers` on a stored expression `tree` (a `pg_node_tree`, as SQL) that calls one, as SQL. PostgreSQL
    records no dependency on a function `initdb` made below oid 12000, as these are, so a domain's check or an argument
    default calling one is read from the expression itself, which names a call's function by its oid (`:funcid`, or
    `:opfuncid` for an operator's)."""
    call = _text("'funcid '", _oid_text("rd.oid"), "' '")
    return f"JOIN readers AS rd ON pg_catalog.strpos(CAST({tree} AS pg_catalog.text), {call}) {GT} 0"


# A function written in SQL whose whole body applies one operator of a named schema to its two arguments, as
# `SELECT $2 OPERATOR(public.&&) $1` (or `$1 ... $2`): it runs that operator and nothing else, its operator named with
# its schema and its arguments' types exactly, so no search path reaches it and PostgreSQL resolves the one operator of
# that schema with those types. Trusted as that operator is, and no more: (function, operator) here is an edge the walk
# below follows. Each condition is the function's own: written in SQL, its body text (no body parsed when it was made,
# `prosqlbody`, which PostgreSQL runs in place of the text), a plain function returning one value of the operator's
# result type; two arguments, neither of a polymorphic or other pseudo-type, with no defaults or modes; a superuser's;
# not SECURITY DEFINER; no settings of its own; no planner support function; the body matching the whole of
# `_WRAPPER_BODY`, its schema and symbol unquoted, a temporary schema not one of them.
_WRAPPER_BODY = ("^[[:space:]]*SELECT[[:space:]]+[$]([12])[[:space:]]+OPERATOR[(]([a-z_][a-z0-9_]*)[.]"
                 "([-+*/<>=~!@#^&|]+)[)][[:space:]]+[$]([12])[[:space:]]*;?[[:space:]]*$")
_SQL = 14


def _wrappers(superuser: Callable[[str], str]) -> str:
    """The exact wrappers, as (function, operator), with `superuser` the superuser test (`function_statements`)."""
    return (
        "SELECT wb.fid, o.oid AS target FROM ("
        f"SELECT p.oid AS fid, p.proargtypes AS args, p.prorettype AS result, "
        f"pg_catalog.regexp_match(p.prosrc, CAST('{_WRAPPER_BODY}' AS pg_catalog.text)) AS g "
        "FROM pg_catalog.pg_proc AS p "
        f"WHERE {made_later('p.oid')} AND p.prolang {EQ} {oid_constant(_SQL)} AND p.prosqlbody IS NULL "
        f"AND p.prokind {EQ} 'f' AND NOT p.proretset AND p.pronargs {EQ} 2 AND p.pronargdefaults {EQ} 0 "
        f"AND p.proargmodes IS NULL AND NOT p.prosecdef AND p.proconfig IS NULL "
        f"AND CAST(p.prosupport AS pg_catalog.oid) {EQ} {oid_constant(0)} "
        f"AND {superuser('p.proowner')} "
        "AND NOT EXISTS (SELECT 1 FROM pg_catalog.pg_type AS pt "
        f"WHERE (pt.oid {EQ} p.proargtypes[0] OR pt.oid {EQ} p.proargtypes[1]) AND pt.typtype {EQ} 'p')"
        ") AS wb "
        f"JOIN pg_catalog.pg_namespace AS wn ON wn.nspname {EQ} wb.g[2] "
        f"JOIN pg_catalog.pg_operator AS o ON o.oprnamespace {EQ} wn.oid AND o.oprname {EQ} wb.g[3] "
        f"AND o.oprresult {EQ} wb.result AND ("
        # Each order of the arguments its own branch, every array index a constant: sqlglot writes a computed index
        # back with an operator of its own added, which no search path should resolve.
        f"(wb.g[1] {EQ} '1' AND wb.g[4] {EQ} '2' AND o.oprleft {EQ} wb.args[0] AND o.oprright {EQ} wb.args[1]) OR "
        f"(wb.g[1] {EQ} '2' AND wb.g[4] {EQ} '1' AND o.oprleft {EQ} wb.args[1] AND o.oprright {EQ} wb.args[0])) "
        f"WHERE pg_catalog.left(wb.g[2], 7) {NE} 'pg_temp'")

# The functions and operators this engine does not trust, as the recursive query the unnamed-code statement starts
# with (`_not_trusted_query`): `not_trusted`, one row each, its catalogue (`_PG_PROC` or `_PG_OPERATOR`) and its oid.
# What `initdb` made is trusted, wherever it is, but the readers (`_READERS`); and nothing made later is but by this
# test, a superuser being one by the path's superuser test (`function_statements`):
#   * a function only where a superuser owns it, as nothing an ordinary role made or holds is; it is not an aggregate,
#     whose state, final and combine functions run where it is called; it is written in C or is internal, so it runs
#     compiled code and no statement of its own (a SQL or PL/pgSQL body looks each name in it up on the caller's search
#     path as it runs, and one parsed when it was made runs what it named then), or it is an operator's exact wrapper
#     (`_wrappers`); every function and operator made later that `pg_depend` records it depends on, its argument
#     defaults' and its planner support function among them, passes this test in turn, and anything else made later it
#     depends on is one of `_READ_ON_ITS_OWN`: never a relation, a table or a view, whose rules, row policies and
#     column defaults run when it is read, nor an object of any other kind; and its argument defaults call none of the
#     readers, nor is it one;
#   * an operator only where a superuser owns it, and its function, its estimators (which run as a statement is
#     planned), its negator and its commutator (the planner may put either in its place, and an estimator runs the
#     commutator's function over a column's statistics) pass that test, none of them a reader.
# So the query reads `fails_alone`, the readers and the functions and operators made later that fail a test of their
# own -- a function by its owner, kind or language, a dependency of a kind not allowed or a default calling a reader, an
# operator by its owner -- and adds to it each that passes those but depends on one already added, a level at a time,
# until nothing is added. UNION keeps each once, so a cycle ends. Only what passes its own test is followed
# (`depends_on`), so the recursion walks the few functions and operators that could be trusted, not every function a
# database defines.
_LATER_PROC, _LATER_OPERATOR = made_later("p.oid"), made_later("po.oid")
# A function that may be trusted, but for its owner and what it depends on: not an aggregate, and compiled.
_COMPILED = f"p.prokind {NE} 'a' AND (p.prolang {EQ} {oid_constant(_INTERNAL)} OR p.prolang {EQ} {oid_constant(_C)})"
_A_WRAPPER = f"EXISTS (SELECT 1 FROM wrappers AS w WHERE w.fid {EQ} p.oid)"
_OPERATOR_FIELDS = ("oprcode", "oprrest", "oprjoin")
# What each function and operator made later that may be trusted depends on, as (catalogue, oid, its catalogue, its
# oid): for a function, everything made later that `pg_depend` records, and a wrapper's operator; for an operator, its
# function and its estimators, made later or a reader, and its negator and commutator made later, which `pg_depend`
# does not record.
_DEPENDS_ON = " UNION ALL ".join(
    [f"SELECT CAST({_PG_PROC} AS pg_catalog.oid), p.oid, pd.refclassid, pd.refobjid FROM pg_catalog.pg_proc AS p "
     f"JOIN pg_catalog.pg_depend AS pd ON pd.classid {EQ} {oid_constant(_PG_PROC)} AND pd.objid {EQ} p.oid "
     f"WHERE {_LATER_PROC} AND ({_COMPILED} OR {_A_WRAPPER}) AND {made_later('pd.refobjid')}",
     f"SELECT CAST({_PG_PROC} AS pg_catalog.oid), w.fid, CAST({_PG_OPERATOR} AS pg_catalog.oid), w.target "
     "FROM wrappers AS w"]
    + [f"SELECT CAST({_PG_OPERATOR} AS pg_catalog.oid), po.oid, CAST({_PG_PROC} AS pg_catalog.oid), "
       f"CAST(po.{runs} AS pg_catalog.oid) FROM pg_catalog.pg_operator AS po "
       f"WHERE {_LATER_OPERATOR} AND ({made_later(f'CAST(po.{runs} AS pg_catalog.oid)')} OR EXISTS (SELECT 1 "
       f"FROM readers AS rd WHERE rd.oid {EQ} CAST(po.{runs} AS pg_catalog.oid)))" for runs in _OPERATOR_FIELDS]
    + [f"SELECT CAST({_PG_OPERATOR} AS pg_catalog.oid), po.oid, CAST({_PG_OPERATOR} AS pg_catalog.oid), po.{other} "
       f"FROM pg_catalog.pg_operator AS po WHERE {_LATER_OPERATOR} AND {made_later('po.' + other)}"
       for other in ("oprnegate", "oprcom")])
_ALLOWED_REFERENCE = " OR ".join(
    f"d.ref_cls {EQ} {oid_constant(oid)}" for oid in (_PG_PROC, _PG_OPERATOR, *_READ_ON_ITS_OWN.values()))


def _not_trusted_query(superuser: Callable[[str], str]) -> str:
    """The common table expressions ending in `not_trusted`, with `superuser` the superuser test."""
    return (
        # MATERIALIZED: each read once, not again at each level of the recursion or by each test that reads it.
        f"readers(oid) AS MATERIALIZED ({_READERS}), "
        f"wrappers(fid, target) AS MATERIALIZED ({_wrappers(superuser)}), "
        f"depends_on(cls, oid, ref_cls, ref_oid) AS MATERIALIZED ({_DEPENDS_ON}), "
        # The argument defaults of each compiled function made later, as text once: any other function made later is
        # not trusted whatever its defaults call.
        "compiled_defaults(oid, tree) AS MATERIALIZED (SELECT p.oid, CAST(p.proargdefaults AS pg_catalog.text) "
        f"FROM pg_catalog.pg_proc AS p WHERE {_LATER_PROC} AND {_COMPILED} AND p.proargdefaults IS NOT NULL), "
        "fails_alone(cls, oid) AS MATERIALIZED ("
        f"SELECT CAST({_PG_PROC} AS pg_catalog.oid), rd.oid FROM readers AS rd "
        f"UNION ALL SELECT CAST({_PG_PROC} AS pg_catalog.oid), p.oid FROM pg_catalog.pg_proc AS p "
        f"WHERE {_LATER_PROC} AND NOT ({_COMPILED} AND {superuser('p.proowner')}) AND NOT {_A_WRAPPER} "
        f"UNION ALL SELECT CAST({_PG_PROC} AS pg_catalog.oid), cd.oid FROM compiled_defaults AS cd "
        f"{_calls_a_reader('cd.tree')} "
        f"UNION ALL SELECT d.cls, d.oid FROM depends_on AS d WHERE d.cls {EQ} {oid_constant(_PG_PROC)} "
        f"AND NOT ({_ALLOWED_REFERENCE}) "
        f"UNION ALL SELECT CAST({_PG_OPERATOR} AS pg_catalog.oid), po.oid FROM pg_catalog.pg_operator AS po "
        f"WHERE {_LATER_OPERATOR} AND NOT {superuser('po.oprowner')}), "
        "untrusted(cls, oid) AS ("
        f"SELECT d.cls, d.oid FROM depends_on AS d JOIN fails_alone AS f ON f.cls {EQ} d.ref_cls "
        f"AND f.oid {EQ} d.ref_oid "
        f"UNION SELECT d.cls, d.oid FROM untrusted AS u JOIN depends_on AS d ON d.ref_cls {EQ} u.cls "
        f"AND d.ref_oid {EQ} u.oid), "
        "not_trusted(cls, oid) AS MATERIALIZED ("
        "SELECT f.cls, f.oid FROM fails_alone AS f UNION ALL SELECT u.cls, u.oid FROM untrusted AS u)")


def untrusted_among(functions: Sequence[int], superuser: Callable[[str], str], before: str = "") -> str:
    """The statement listing which of `functions` (oids of `pg_proc`) this engine does not trust, as
    `unnamed_user_code`'s walk reads them (`_not_trusted_query`), each as a bigint: with `superuser` the superuser test,
    and `before` common table expressions that test reads, written ahead of the walk's own (empty for none)."""
    oids = list(dict.fromkeys(functions))
    if not oids:
        raise ValueError("no function to read")
    listed = " OR ".join(f"nt.oid {EQ} {oid_constant(oid)}" for oid in oids)
    return (f"WITH RECURSIVE {before + ', ' if before else ''}{_not_trusted_query(superuser)} "
            f"SELECT CAST(nt.oid AS bigint) AS function_oid FROM not_trusted AS nt "
            f"WHERE nt.cls {EQ} {oid_constant(_PG_PROC)} AND ({listed})")


def _not_trusted(catalogue: str, oid: str) -> str:
    """A join of `not_trusted` (`_not_trusted_query`) on the object of catalogue `catalogue` and oid `oid`
    (expressions, `catalogue` of type oid), as SQL: each test below reads it as a join, or as an EXISTS the planner
    makes one, so it hashes `not_trusted` once for the test and costs it as it runs it."""
    return f"JOIN not_trusted AS nt ON nt.cls {EQ} {catalogue} AND nt.oid {EQ} CAST({oid} AS pg_catalog.oid)"


def _listed(catalogue: int, oid: str) -> str:
    """Whether the object of catalogue `catalogue` and oid `oid` (an expression) is one this engine does not trust, as
    an EXISTS the planner makes a join of."""
    return (f"EXISTS (SELECT 1 FROM not_trusted AS nt WHERE nt.cls {EQ} {oid_constant(catalogue)} "
            f"AND nt.oid {EQ} {oid})")


# A type's own functions, which PostgreSQL runs as a value of it is read, written, sent, given a modifier, analysed or
# subscripted; and a range type's, which it runs to make a value canonical and, planning a statement, to measure the
# distance between two.
_TYPE_FUNCTIONS = tuple(f"ty.{column}" for column in (
    "typinput", "typoutput", "typreceive", "typsend", "typmodin", "typmodout", "typanalyze", "typsubscript"))
_RANGE_FUNCTIONS = ("r.rngcanonical", "r.rngsubdiff")


def _unnamed_user_code(reached: str, superuser: Callable[[str], str]) -> CatalogueStatement:
    """The operators in a schema `reached` names or in `pg_catalog`, the casts, the domains, the types and the operator
    families that this engine does not trust (`_not_trusted_query`), with `superuser` the superuser test:

      * an operator this engine does not trust: one made later that a role other than a superuser owns, or whose
        function, estimators, negator or commutator is not trusted;
      * a cast made later, unless a superuser owns both its source and its target type and its function, where it has
        one, is trusted. A cast has no owner of its own, and making one takes owning one of its two types;
      * a domain whose check runs a function or an operator that is not trusted: PostgreSQL runs it on a value cast to
        the domain and on one written to a column of it. Its owner is not read: a check running only trusted functions
        and operators runs nothing of a role's;
      * a type whose own functions (`_TYPE_FUNCTIONS`, `_RANGE_FUNCTIONS`) include one that is not trusted. Its owner
        is not read either: a type whose functions are trusted runs nothing of its owner's, as an enum an ordinary role
        makes runs PostgreSQL's own input and output;
      * an operator family, any one, that holds a support function or an operator that is not trusted: PostgreSQL
        sorts, groups and indexes a value with its type's default family's functions, and an `ORDER BY ... USING` an
        operator with the family that holds it. Each operator of such a family is listed through the family.

    Measured on PostgreSQL 16, an ordinary role cannot make an object in `pg_catalog`, give one it made to a superuser,
    make a cast between two types it does not own, or make an operator class or family; and a trusted extension an
    ordinary role installs (PostgreSQL 13 on) is made by the bootstrap superuser, its operators, their functions and its
    types all owned by it: `pg_trgm`, `hstore` and `citext` were, and the functions their operators, casts, types and
    operator families run are C or internal.

    An operator in a schema off the search path is reached only by `OPERATOR(schema.symbol)`, which the decider refuses
    unless the schema is `pg_catalog`; a cast, a domain, a type and an operator family are reached wherever their types
    are, so every one is read. Each row is what it is, in words, then its kind and its oid, the order the rows come in,
    which no two of them share."""
    # Each row's words, as `_text` joins them.
    operator_named = _text("'operator '", "n.nspname", "'.'", "o.oprname", "' ('", _type("o.oprleft"), "', '",
                           _type("o.oprright"), "')'")
    cast_named = _text("'cast from '", _type("c.castsource"), "' to '", _type("c.casttarget"))
    domain_named, type_named = _text("'domain '", _type("dt.oid")), _text("'type '", _type("ty.oid"))
    family_named = _text("'operator family '", "n.nspname", "'.'", "f.opfname", "' ('", "am.amname", "')'")
    operators = (
        f"SELECT {operator_named} AS description, 'operator' AS kind, CAST(o.oid AS bigint) AS object_id "
        f"FROM pg_catalog.pg_operator AS o JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} o.oprnamespace "
        f"WHERE {_reached_or_pg_catalog(reached)} AND {_listed(_PG_OPERATOR, 'o.oid')}")
    # A cast made later between types a role other than a superuser owns; and one between types a superuser owns whose
    # function is not trusted. Two parts, which no cast is in both of, so each test is a join.
    cast = (f"SELECT {cast_named}, 'cast', CAST(c.oid AS bigint) "
            f"FROM pg_catalog.pg_cast AS c JOIN pg_catalog.pg_type AS s ON s.oid {EQ} c.castsource "
            f"JOIN pg_catalog.pg_type AS t ON t.oid {EQ} c.casttarget WHERE {made_later('c.oid')} AND ")
    owners = f"{superuser('s.typowner')} AND {superuser('t.typowner')}"
    casts = (f"{cast}NOT ({owners}) UNION ALL "
             f"{cast}{owners} AND {_listed(_PG_PROC, 'c.castfunc')}")
    # What a domain's checks run: a function or an operator made later, as `pg_depend` records it for each; and a
    # reader, as the check's stored expression names it.
    domains = (
        f"SELECT {domain_named}, 'domain', CAST(dt.oid AS bigint) "
        f"FROM pg_catalog.pg_type AS dt WHERE dt.typtype {EQ} 'd' AND EXISTS (SELECT 1 FROM ("
        f"SELECT k.contypid AS domain FROM pg_catalog.pg_constraint AS k JOIN pg_catalog.pg_depend AS dep "
        f"ON dep.classid {EQ} {oid_constant(_PG_CONSTRAINT)} AND dep.objid {EQ} k.oid "
        f"{_not_trusted('dep.refclassid', 'dep.refobjid')} "
        f"UNION ALL SELECT k.contypid FROM pg_catalog.pg_constraint AS k {_calls_a_reader('k.conbin')} "
        f"WHERE k.contypid {NE} {oid_constant(0)} AND k.conbin IS NOT NULL) AS checked "
        f"WHERE checked.domain {EQ} dt.oid)")
    # Each type, `initdb`'s included (a superuser may give a type another function with ALTER TYPE), one of whose own
    # functions is not trusted: read where `pg_depend` records the type depending on the function, as PostgreSQL
    # records it for each of a type's own functions that `initdb` did not make, so the test is one join.
    own = " OR ".join(f"td.refobjid {EQ} CAST({each} AS pg_catalog.oid)" for each in _TYPE_FUNCTIONS + _RANGE_FUNCTIONS)
    types = (
        f"SELECT {type_named}, 'type', CAST(ty.oid AS bigint) "
        f"FROM pg_catalog.pg_type AS ty LEFT JOIN pg_catalog.pg_range AS r ON r.rngtypid {EQ} ty.oid "
        f"WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_depend AS td "
        f"{_not_trusted(oid_constant(_PG_PROC), 'td.refobjid')} WHERE td.classid {EQ} {oid_constant(_PG_TYPE)} "
        f"AND td.objid {EQ} ty.oid AND td.refclassid {EQ} {oid_constant(_PG_PROC)} AND ({own}))")
    # Each operator family, `initdb`'s included (a superuser may add to any family with ALTER OPERATOR FAMILY), that
    # holds a support function or an operator that is not trusted.
    families = (
        f"SELECT {family_named}, 'operator family', CAST(f.oid AS bigint) "
        f"FROM pg_catalog.pg_opfamily AS f JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} f.opfnamespace "
        f"JOIN pg_catalog.pg_am AS am ON am.oid {EQ} f.opfmethod "
        "WHERE EXISTS (SELECT 1 FROM ("
        f"SELECT ap.amprocfamily AS family FROM pg_catalog.pg_amproc AS ap "
        f"{_not_trusted(oid_constant(_PG_PROC), 'ap.amproc')} UNION ALL "
        f"SELECT ao.amopfamily FROM pg_catalog.pg_amop AS ao {_not_trusted(oid_constant(_PG_OPERATOR), 'ao.amopopr')}"
        f") AS held WHERE held.family {EQ} f.oid)")
    # The outer WHERE holds no condition of its own: a page after the first ANDs its continuation onto it.
    return CatalogueStatement(
        f"WITH RECURSIVE {_not_trusted_query(superuser)} "
        f"SELECT u.description, u.kind, u.object_id FROM ({operators} UNION ALL {casts} UNION ALL {domains} "
        f"UNION ALL {types} UNION ALL {families}) AS u "
        "WHERE TRUE", ("u.kind", "u.object_id"), (1, 2))


def function_statements(reached: str, read: str, *, superuser: Callable[[str], str]) -> dict[str, CatalogueStatement]:
    """Each function-inventory method's statement (`SourceAdapter`'s `user_functions`, `builtin_functions`,
    `reachable_user_functions`, `virtual_columns` and `unnamed_user_code`), where `reached` is the condition on
    `n.nspname` that a schema an unqualified name reaches meets, and `read` the one a relation (`c`, in its schema `n`)
    a statement reads meets: `CONFIGURED_SCHEMA` for both in Superset mode; `ON_SEARCH_PATH` and `LATER_RELATIONS` on
    the direct adapter, which has no configured schema, and whose statements may read a table of any schema. `superuser`
    gives, for an expression giving a role's oid, whether that role is a superuser, as SQL: `rolsuper` on the direct
    adapter, `holds_the_bootstrap_superusers_privileges` in Superset mode. No default: each path says which it asks.

    A function `initdb` made in `pg_catalog` is a builtin; every function made later is a user's, in `pg_catalog` too,
    where a superuser can add one: an unqualified call reaches it there as it reaches a builtin."""
    return {
        # Every function made later, in any schema: a query may call one in another schema by its qualified name.
        # DISTINCT makes a function's lowered name unique.
        "user_functions": CatalogueStatement(f"{_FUNCTIONS} WHERE {_LATER_PROC}", (_FUNCTION_NAME,), (0,)),
        "builtin_functions": CatalogueStatement(
            f"{_FUNCTIONS} WHERE n.nspname {EQ} 'pg_catalog' AND NOT {_LATER_PROC}", (_FUNCTION_NAME,), (0,)),
        # What an unqualified call can reach beside the builtins: the functions made later in a schema `reached`
        # names, or in `pg_catalog`.
        "reachable_user_functions": CatalogueStatement(
            f"{_FUNCTIONS} WHERE {_reached_or_pg_catalog(reached)} AND {_LATER_PROC}", (_FUNCTION_NAME,), (0,)),
        # A virtual column's expression runs as the column is read (Postgres 18 onward); a stored one's ran when the
        # row was written.
        "virtual_columns": CatalogueStatement(
            "SELECT c.relname AS table_name, a.attname AS column_name, "
            "pg_catalog.pg_get_expr(d.adbin, d.adrelid) AS expression, a.attnum AS column_number "
            f"FROM pg_catalog.pg_attribute AS a JOIN pg_catalog.pg_class AS c ON c.oid {EQ} a.attrelid "
            f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace "
            f"JOIN pg_catalog.pg_attrdef AS d ON d.adrelid {EQ} a.attrelid AND d.adnum {EQ} a.attnum "
            f"WHERE {read} AND a.attgenerated {EQ} 'v' AND a.attnum {GT} 0 AND NOT a.attisdropped",
            ("c.relname", "a.attnum"), (0, 3)),
        "unnamed_user_code": _unnamed_user_code(reached, superuser),
    }

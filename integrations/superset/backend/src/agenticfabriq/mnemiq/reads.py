"""The extension's read tools, one function per tool, as `writes` has the write tools: `tools.py` registers them on
Superset's MCP service, which runs each as the caller its token names (`mcp_auth_hook`, `superset/mcp_service/auth.py`).

They change nothing. Two open a connection to the database as the caller and run fixed statements that read no data:
`session_binding`, and `catalogue_read`, which reads the functions, synonyms and virtual columns of the schema the
caller's session logs in as from Oracle's data dictionary; the others read Superset's own metadata. Each keeps the write
tools' rules that apply to a read:

- Its answer is short and structured; Superset's own text never reaches it.
- An object the caller may not read is left out of an answer about several, or answered as one that does not exist,
  by the same check Superset's own tools use (`can_access_datasource`, `can_access_chart`, `can_access_dashboard`),
  so an object out of reach reads as one that is not there. Except `table_rules`, which answers whether a row rule
  applies to the caller on a table through every dataset of it Superset's own lookup finds, the ones the caller may
  not read among them, and only that: never the rule, its clause, its roles or the dataset.
- It takes no user id from the caller.

An editor's label (`Subject.label`) is returned only for an object the caller may read, and only in the answer
itself, which mnemiq passes to the person's panel; no label goes into a log line or an error.

Superset's MCP response size guard (`superset/mcp_service/middleware.py`, `ResponseSizeGuardMiddleware`) does not
truncate an extension tool's answer: over its limit (50,000 bytes by default) the call fails with Superset's own text.
So every read tool keeps its answer under `MAX_ANSWER_BYTES` itself: `row_rules`, whose at most 20 entries are a few
bytes each, by its size alone; `get_layout` refuses a layout over it with `{"too_large": True}`, and `table_rules`,
which echoes the names it is asked, a request whose answer would be over it, the same way, as `tables_read` does an
answer naming more tables than fit; `catalogue_read` by answering its rows a page at a time; and the tools that answer
a list of objects by one helper (`fit`), which keeps their envelope and answers each entry that does not fit as
`{<id field>: N, "too_large": True}` (entries fill in request order, and once one does not fit the rest are marked). A
caller treats a marked entry as unanswered.

Superset is imported inside the tools, as in `writes`, so this module imports without it.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
from typing import Any

from agenticfabriq.mnemiq import writes
from agenticfabriq.mnemiq.writes import _Field

logger = logging.getLogger(__name__)

MAX_DATASETS = 20
MAX_CHARTS = 100
MAX_DASHBOARDS = 20
MAX_TABLES = 50
# A table's name, and a schema's, as long as Superset holds one (`SqlaTable.table_name` and `SqlaTable.schema`).
MAX_TABLE_NAME = 250
MAX_SCHEMA_NAME = 255
# The longest statement `tables_read` reads, in bytes of its UTF-8 text: rc2's own default bound on a script it parses
# (`SQL_MAX_PARSE_LENGTH` in `superset/config.py`).
MAX_SQL_BYTES = 1_000_000
# The markers Superset renders a text as a template by, which mnemiq never sends (`JINJA_DELIMITERS` in
# `mnemiq/superset/adapter.py`): `tables_read` reads no text holding one, wherever it stands in it.
TEMPLATE_MARKERS = ("{{", "{%", "{#")
# The longest Oracle service name `session_binding` takes, as a schema's.
MAX_SERVICE_NAME = MAX_SCHEMA_NAME
# What `session_binding` runs, word for word: the session's login user, the service it reached and its current schema,
# each as Oracle stores it. DUAL is the only table it reads.
SESSION_SQL = "SELECT USER, SYS_CONTEXT('USERENV','SERVICE_NAME'), SYS_CONTEXT('USERENV','CURRENT_SCHEMA') FROM DUAL"
# The backend of a database `session_binding` reads a session of, as rc2's `Database.backend` names it.
ORACLE = "oracle"
# The rule `tables_read` renders a statement with on every table it reads: a predicate true of every row, read by the
# statement's own `parse_predicate`, so the rendering is what Superset would run were a rule to apply to each table.
PLACEHOLDER_RULE = "1 = 1"
# The only nodes a template processor's environment parses plain text to (`jinja2.nodes`): `tables_read` reads no text
# its database's processor would read as anything more.
_PLAIN_TEXT_NODES = frozenset({"Template", "Output", "TemplateData"})
# An answer larger than this, in bytes of its JSON text, is not sent: well under the guard's 50,000.
MAX_ANSWER_BYTES = 40_000
MAX_LAYOUT_BYTES = MAX_ANSWER_BYTES
TOO_LARGE = {"too_large": True}

# The kinds of catalogue `catalogue_read` reads, each answered as rows of texts this wide, in order: the functions a
# schema defines (a name), what each name asked reaches through a synonym (the name, and `function` or `link`), what
# each qualified call asked reaches (its two or three parts, a third left empty for a call of two, and `function`,
# `oracle`, `link` or `placed`), and the schema's virtual columns (a table and a column, each as Oracle stores it, and its
# expression). mnemiq's `mnemiq.superset.extension.CATALOGUE_KINDS`.
CATALOGUE_KINDS = {"functions": 1, "synonyms": 2, "qualified": 4, "stored_virtual_columns": 3}
# The most names one read of the synonyms asks about, and the longest: an Oracle name is at most 128 bytes.
MAX_CALLED_NAMES = 100
MAX_CALLED_NAME = 128
# What `catalogue_read` runs. The session's login, read first: the tool reads the catalogue of no other schema.
LOGIN_SQL = "SELECT USER FROM DUAL"
# A schema's standalone functions, object types and operators, each of which answers an unqualified call of its name
# (a type's constructor, an operator's function), and its packages' members, which a statement reaches by naming the
# package: word for word as direct mode's `OracleAdapter.user_functions` reads them (`mnemiq/adapters/oracle.py`).
FUNCTIONS_SQL = ("SELECT DISTINCT lower(object_name) AS name FROM all_objects "
                 "WHERE owner = :owner AND object_type IN ('FUNCTION', 'TYPE', 'OPERATOR') "
                 "UNION "
                 "SELECT DISTINCT lower(procedure_name) FROM all_procedures "
                 "WHERE owner = :owner AND object_type = 'PACKAGE' "
                 "  AND procedure_name IS NOT NULL")
# The synonyms of the names asked, in the schema or PUBLIC, found by name folded as an unquoted call folds it, `{names}`
# the binds `:n0`, `:n1`, ...: word for word as direct mode's per-name answer finds them
# (`OracleAdapter.resolve_called_functions`). `ALL_OBJECTS` answers this by name, where `ALL_SYNONYMS` costs its size.
CANDIDATES_SQL = ("SELECT owner, object_name, lower(object_name) FROM all_objects WHERE object_type = 'SYNONYM' "
                  "  AND owner IN (:owner, 'PUBLIC') AND lower(object_name) IN ({names})")
# One hop of a chain, by stored owner and name, which `ALL_SYNONYMS` answers from its index: word for word as direct
# mode's `OracleAdapter._out_of_sight` follows one.
HOP_SQL = ("SELECT table_owner, table_name, db_link FROM all_synonyms "
           "WHERE owner = :owner AND synonym_name = :name")
# What a name names where a chain ends, among the object types that share the namespace a schema-level name resolves
# in (direct mode's `_SHARED_NAMESPACE`; a private synonym shares it too, and is followed by `HOP_SQL` instead).
OBJECT_SQL = ("SELECT object_type FROM all_objects WHERE owner = :owner AND object_name = :name "
              "AND object_type IN ('TABLE', 'VIEW', 'SEQUENCE', 'PROCEDURE', 'FUNCTION', 'PACKAGE', 'TYPE', "
              "'OPERATOR', 'MATERIALIZED VIEW')")
# Of those, the types that hold no code a call could run: a chain ending at one reaches no function.
_DATA_TYPES = frozenset({"TABLE", "VIEW", "SEQUENCE", "MATERIALIZED VIEW"})
# The types a qualifier names when a call is a member of it: a package's function, or an object type's static method.
_MEMBER_HOLDERS = frozenset({"PACKAGE", "TYPE"})
# The members of Oracle's own packages a qualified call may reach, by the package's owner and name as the catalogue
# resolves them: functions of their arguments alone, which read no table. DBMS_LOB's SUBSTR, INSTR and GETLENGTH read a
# file on the database server where their argument is a BFILE; only a column the grant lists can be one there, since
# BFILENAME, which makes one, is refused. Every other member of an Oracle-maintained package or type, and every function
# of an Oracle-maintained schema, is a function a call is refused for. A `*` stands for any run of characters. mnemiq's
# own list (`mnemiq.adapters.oracle.ORACLE_ALLOWED`), word for word.
ORACLE_ALLOWED: dict[tuple[str, str], tuple[str, ...]] = {
    ("SYS", "DBMS_LOB"): ("SUBSTR", "INSTR", "GETLENGTH", "COMPARE", "GETCHUNKSIZE", "ISTEMPORARY"),
    ("SYS", "UTL_RAW"): ("CAST_TO_*", "CAST_FROM_*", "LENGTH", "SUBSTR", "CONCAT", "REVERSE", "COMPARE", "CONVERT",
                         "TRANSLATE", "BIT_*"),
    ("SYS", "UTL_ENCODE"): ("BASE64_ENCODE", "BASE64_DECODE"),
    ("SYS", "UTL_I18N"): ("RAW_TO_CHAR", "STRING_TO_RAW", "*_REFERENCE"),
    ("SYS", "DBMS_XMLGEN"): ("CONVERT",),
    ("SYS", "DBMS_ASSERT"): ("ENQUOTE_*",),
    ("SYS", "DBMS_CRYPTO"): ("HASH", "MAC"),
    ("SYS", "DBMS_UTILITY"): ("GET_HASH_VALUE",),
    ("SYS", "DBMS_RANDOM"): ("VALUE", "STRING"),
}
# The schemas Oracle maintains, as stored: a PUBLIC synonym counts only where its chain ends outside them.
ORACLE_MAINTAINED_SQL = "SELECT username FROM all_users WHERE oracle_maintained = 'Y'"
# A schema's virtual columns, whose expressions run as the column is read: word for word as direct mode's
# `OracleAdapter.virtual_columns` reads them, each table's and column's name as Oracle stores it, the table's what
# Superset's access check is asked by.
VIRTUAL_COLUMNS_SQL = ("SELECT table_name, column_name, data_default "
                       "FROM all_tab_cols WHERE owner = :owner AND virtual_column = 'YES'")


def _distinct_ids(limit: int):
    def read(value: Any) -> list[int]:
        found = list(dict.fromkeys(writes._ids(value)))
        if len(found) > limit:
            raise ValueError("too many ids")
        return found

    return read


def _distinct_names(limit: int):
    def read(value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("not a list")
        found = list(dict.fromkeys(writes._text(MAX_TABLE_NAME)(item) for item in value))
        if len(found) > limit:
            raise ValueError("too many names")
        return found

    return read


def _statement_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > MAX_SQL_BYTES:
        raise ValueError("not a statement's text")
    return value


def _called_names(value: Any) -> list[str]:
    """The names a statement calls, each once, in order: at most `MAX_CALLED_NAMES`, each a short text."""
    if not isinstance(value, list):
        raise ValueError("not a list")
    found = list(dict.fromkeys(writes._text(MAX_CALLED_NAME)(item) for item in value))
    if not found or len(found) > MAX_CALLED_NAMES:
        raise ValueError("no names, or too many")
    return found


def _qualified_calls(value: Any) -> list[list[str]]:
    """The qualified calls a statement makes, each its two or three parts as Oracle stores them, each call once, in
    order: at most `MAX_CALLED_NAMES`, each part a short text."""
    if not isinstance(value, list):
        raise ValueError("not a list")
    found: list[list[str]] = []
    for call in value:
        if not isinstance(call, list) or len(call) not in (2, 3):
            raise ValueError("not a call of two or three parts")
        read = [writes._text(MAX_CALLED_NAME)(part) for part in call]
        if read not in found:
            found.append(read)
    if not found or len(found) > MAX_CALLED_NAMES:
        raise ValueError("no calls, or too many")
    return found


def _catalogue_row(value: Any) -> list[str]:
    """A row `catalogue_read` answered, sent back to continue after it: one to four texts, none longer than an answer
    holds. Its width is checked against the kind's by the tool."""
    if not isinstance(value, list) or not 1 <= len(value) <= max(CATALOGUE_KINDS.values()) \
            or not all(isinstance(item, str) and len(item.encode()) <= MAX_ANSWER_BYTES for item in value):
        raise ValueError("not a row of the catalogue")
    return list(value)


# Every read tool's request, field by field.
REQUESTS: dict[str, dict[str, _Field]] = {
    "dataset_metrics": {"dataset_ids": _Field(_distinct_ids(MAX_DATASETS))},
    "editors_of": {"chart_ids": _Field(_distinct_ids(MAX_CHARTS), False, []),
                   "dataset_ids": _Field(_distinct_ids(MAX_DATASETS), False, []),
                   "dashboard_ids": _Field(_distinct_ids(MAX_DASHBOARDS), False, [])},
    "get_layout": {"dashboard_id": writes._DASHBOARD_ID},
    "row_rules": {"dataset_ids": _Field(_distinct_ids(MAX_DATASETS))},
    "table_rules": {"database_id": _Field(writes._an_id), "schema": _Field(writes._text(MAX_SCHEMA_NAME)),
                    "tables": _Field(_distinct_names(MAX_TABLES))},
    "tables_read": {"database_id": _Field(writes._an_id), "schema": _Field(writes._text(MAX_SCHEMA_NAME)),
                    "sql": _Field(_statement_text)},
    "session_binding": {"database_id": _Field(writes._an_id), "service": _Field(writes._text(MAX_SERVICE_NAME)),
                        "schema": _Field(writes._text(MAX_SCHEMA_NAME))},
    "catalogue_read": {"database_id": _Field(writes._an_id), "schema": _Field(writes._text(MAX_SCHEMA_NAME)),
                       "kind": _Field(writes._one_of(tuple(CATALOGUE_KINDS))),
                       "after": _Field(_catalogue_row, False, None),
                       "names": _Field(_called_names, False, None),
                       "calls": _Field(_qualified_calls, False, None)},
}


def _size(answer: Any) -> int:
    return len(json.dumps(answer).encode())


def fit(entries: list, build, mark) -> dict:
    """`build(entries)`'s answer with as many of `entries`, in order, as keep the answer sent within
    `MAX_ANSWER_BYTES`; from the first that does not fit on, each entry is `mark(entry)` in its place. What is measured
    is what would be sent: the entries kept, this one, and the marks of every entry after it. So whenever an entry is
    kept the answer that ends the loop is no larger than the one just measured, and the final answer is within the
    cap (the marks alone, which a request's id limits, are far below it)."""
    marks = [mark(entry) for entry in entries]
    kept = 0
    for index, entry in enumerate(entries):
        if _size(build([*entries[:index + 1], *marks[index + 1:]])) > MAX_ANSWER_BYTES:
            break
        kept = index + 1
    return build([*entries[:kept], *marks[kept:]])


def read(tool: str, request: Any) -> dict:
    """`request` read for the read tool `tool`; raises `Refused` as `writes.read` does."""
    return writes.read(tool, request, REQUESTS)


def _certification(metric: Any) -> dict:
    """The certification a metric's `extra` holds (`CertificationMixin` in rc2: `extra.certification`, with
    `certified_by` and `details`); empty when there is none or `extra` is not a JSON object."""
    extra = writes._stored_object(getattr(metric, "extra", None)) or {}
    found = extra.get("certification")
    return found if isinstance(found, dict) else {}


def metric_answer(metric: Any) -> dict:
    """One metric as the tool answers it. `currency` is rc2's own object, `{symbol, symbolPosition}`, as `CurrencyType`
    reads it; an empty object (what rc2 reads from text it cannot parse) and anything else stored there are answered
    as none."""
    certification = _certification(metric)
    currency = getattr(metric, "currency", None)
    return {"metric_name": metric.metric_name, "expression": metric.expression, "d3format": metric.d3format,
            "currency": (dict(currency) or None) if isinstance(currency, dict) else None,
            "certified_by": certification.get("certified_by"), "certification_details": certification.get("details"),
            "warning_text": metric.warning_text}


@writes._answering("dataset_metrics", REQUESTS)
def dataset_metrics(found: dict) -> dict:
    """Every saved metric of each dataset the caller may access (`can_access_datasource`), in the order asked. A
    dataset the caller may not access, or that does not exist, is left out, so nothing tells the two apart. An empty
    request answers `{"datasets": []}` without touching Superset: mnemiq's client probes with it to tell a Superset
    without this extension from a tool that fails."""
    datasets = []
    for dataset_id in found["dataset_ids"]:
        dataset = writes._dataset(dataset_id)
        if dataset is not None:
            datasets.append({"dataset_id": dataset_id, "metrics": [metric_answer(m) for m in dataset.metrics]})
    return fit(datasets, lambda kept: {"datasets": kept}, lambda d: {"dataset_id": d["dataset_id"], **TOO_LARGE})


def _chart(chart_id: int) -> Any:
    """The chart, when the caller may read it; else None."""
    from superset.daos.chart import ChartDAO

    chart = ChartDAO.find_by_id(chart_id)
    if chart is None or not writes._security().can_access_chart(chart):
        return None
    return chart


def _labels(resource: Any) -> list[str]:
    return sorted({subject.label for subject in resource.editors})


_ID_FIELDS = {"charts": "chart_id", "datasets": "dataset_id", "dashboards": "dashboard_id"}


@writes._answering("editors_of", REQUESTS)
def editors_of(found: dict) -> dict:
    """The editors' labels of each chart, dataset and dashboard asked for that the caller may read, for the person's
    panel (who to ask for access), each with whether the caller edits it (`is_editor`), so a change refuses a
    non-editor before it changes anything. An object the caller may not read, or that does not exist, is left out.
    Asked for no dashboard, the answer holds none: as it was before dashboards were asked for."""
    security = writes._security()
    entries = [("charts", {"chart_id": chart_id, "is_editor": bool(security.is_editor(chart)),
                           "editors": _labels(chart)})
               for chart_id in found["chart_ids"] if (chart := _chart(chart_id)) is not None]
    entries += [("datasets", {"dataset_id": dataset_id, "is_editor": bool(security.is_editor(dataset)),
                              "editors": _labels(dataset)})
                for dataset_id in found["dataset_ids"] if (dataset := writes._dataset(dataset_id)) is not None]
    entries += [("dashboards", {"dashboard_id": dashboard_id, "is_editor": bool(security.is_editor(board)),
                                "editors": _labels(board)})
                for dashboard_id in found["dashboard_ids"] if (board := writes._dashboard(dashboard_id)) is not None]
    kinds = ("charts", "datasets", "dashboards") if found["dashboard_ids"] else ("charts", "datasets")

    def build(kept: list) -> dict:
        return {key: [entry for kind, entry in kept if kind == key] for key in kinds}

    def mark(pair: tuple) -> tuple:
        kind, entry = pair
        # An entry cut for size keeps whether the caller edits it, one bool: only its labels are left out.
        return kind, {_ID_FIELDS[kind]: entry[_ID_FIELDS[kind]], "is_editor": entry["is_editor"], **TOO_LARGE}

    return fit(entries, build, mark)


@writes._answering("get_layout", REQUESTS)
def get_layout(found: dict) -> dict:
    """The dashboard's stored `position_json` as the text it is stored in, and its `changed_on` as ISO 8601 text (what
    MCP's `get_dashboard_info` answers, and `set_layout` takes back as `expect_changed_on`), for a dashboard the caller
    may read; else `{"not_found": "dashboard"}`. An answer over `MAX_ANSWER_BYTES` is `{"too_large": True}`."""
    dashboard = writes._dashboard(found["dashboard_id"])
    if dashboard is None:
        return writes._not_found("dashboard")
    answer = {"dashboard_id": found["dashboard_id"], "position_json": dashboard.position_json,
              "changed_on": dashboard.changed_on.isoformat() if dashboard.changed_on is not None else None}
    if _size(answer) > MAX_ANSWER_BYTES:
        return dict(TOO_LARGE)
    return answer


@writes._answering("row_rules", REQUESTS)
def row_rules(found: dict) -> dict:
    """Whether any row rule applies to the caller on each dataset the caller may access (`can_access_datasource`), in
    the order asked: whether Superset's `security_manager.get_rls_filters` finds a rule attached to the dataset that
    applies to the caller. The guest rules of an embedded dashboard are not counted; a guest is never the caller of
    an MCP tool. Only whether: never a rule's clause, name or roles, which an Alpha may not list. A dataset the caller may not access, or that does not exist, is left out, so nothing tells the two apart.
    At most `MAX_DATASETS` short entries, so the answer is far under `MAX_ANSWER_BYTES`."""
    datasets = []
    for dataset_id in found["dataset_ids"]:
        dataset = writes._dataset(dataset_id)
        if dataset is not None:
            datasets.append({"dataset_id": dataset_id,
                             "applies": bool(writes._security().get_rls_filters(dataset))})
    return {"datasets": datasets}


@writes._answering("table_rules", REQUESTS)
def table_rules(found: dict) -> dict:
    """Whether a row rule applies to the caller on each table asked, by its name in `schema` on the database, in the
    order asked: whether Superset's own lookup of the rules a statement reading the table takes,
    `superset.utils.rls.get_predicates_for_table`, finds any for the caller. The table is looked up as `apply_rls`
    looks up a table a statement reads with no catalog of its own, `Table(name, schema, <the database's default
    catalog>)`, beside that catalog, so the answer is the lookup Superset makes for mnemiq's statements, which name no
    catalog: through every dataset of the table that lookup finds, whether or not the caller may list it. Only whether:
    never a rule's clause, name or roles, nor which dataset carries it.

    A database the caller may not see (Superset's own `DatabaseDAO` filter, as `get_database_info` finds one), or that
    does not exist, is answered `{"not_found": "database"}`, and no table is looked up. A request whose answer would be
    over `MAX_ANSWER_BYTES` (it echoes each name) is answered `{"too_large": True}` before Superset is asked."""
    if _size(_table_rules_answer(found["tables"], lambda name: False)) > MAX_ANSWER_BYTES:
        return dict(TOO_LARGE)
    from superset.daos.database import DatabaseDAO
    from superset.sql.parse import Table
    from superset.utils.rls import get_predicates_for_table

    database = DatabaseDAO.find_by_id(found["database_id"])
    if database is None:
        return writes._not_found("database")
    catalog = database.get_default_catalog()
    return _table_rules_answer(found["tables"], lambda name: bool(get_predicates_for_table(
        Table(name, found["schema"], catalog), database, catalog)))


@writes._answering("tables_read", REQUESTS)
def tables_read(found: dict) -> dict:
    """The tables Superset's own access check reads in one statement's text, as the caller: rc2's
    `process_jinja_sql` (`superset/sql/parse.py`), as `security_manager.raise_for_access` reads a statement, with the
    empty template parameters `execute_sql` renders a statement with. Each table is qualified as the executor qualifies
    a table it applies row rules to (`SQLExecutor._prepare_sql`): by the request's schema, and the database's default
    catalog, where the statement names none of its own. Answered `{"tables": [{catalog, schema, table}, ...], "ruled":
    <text>}`, the tables sorted, each once, and `ruled` the statement as rc2's own `apply_rls` renders it with
    `PLACEHOLDER_RULE` on every one of them, by the method the database's engine applies rules by (`get_rls_method`),
    then `.format()`: what Superset would run were a rule to apply to every table it reads. No rule is read.

    A text holding a template marker (`TEMPLATE_MARKERS`), in a literal or a comment as anywhere, is answered
    `{"unreadable": True}` before anything else: it is never rendered, so no answer carries what a template renders
    to, and Superset is not asked. A database the caller may not see, or that does not exist, is answered
    `{"not_found": "database"}`, as `table_rules` answers one, and the text is not read. A text the database's own
    template processor (`get_template_processor`, which a deployment's `CUSTOM_TEMPLATE_PROCESSORS` decide) parses to
    anything but text, or cannot parse, is answered `{"unreadable": True}`, and is not rendered either. So is a text
    rc2 cannot read, or reads as other than one statement, or as one it does not fully model
    (`has_unparseable_statement`, which its access check refuses under strict scoping), or cannot render with the
    placeholder rule; an answer over `MAX_ANSWER_BYTES` is answered `{"too_large": True}`."""
    from jinja2.exceptions import TemplateError
    from sqlglot.errors import SqlglotError
    from superset.daos.database import DatabaseDAO
    from superset.exceptions import SupersetParseError, SupersetSecurityException
    from superset.sql.parse import process_jinja_sql

    if any(marker in found["sql"] for marker in TEMPLATE_MARKERS):
        return {"unreadable": True}
    database = DatabaseDAO.find_by_id(found["database_id"])
    if database is None:
        return writes._not_found("database")
    if not _plain_text(found["sql"], database):
        return {"unreadable": True}
    catalog = database.get_default_catalog()
    try:
        parsed = process_jinja_sql(found["sql"], database, {})
    except (SupersetParseError, SupersetSecurityException, TemplateError):
        return {"unreadable": True}
    if len(parsed.script.statements) != 1 or parsed.script.has_unparseable_statement:
        return {"unreadable": True}
    [statement] = parsed.script.statements
    tables = {table.qualify(catalog=catalog, schema=found["schema"]) for table in parsed.tables}
    try:
        statement.apply_rls(catalog, found["schema"],
                            {table: [statement.parse_predicate(PLACEHOLDER_RULE)] for table in tables},
                            database.db_engine_spec.get_rls_method())
        ruled = statement.format()
    except (SupersetParseError, SqlglotError):
        return {"unreadable": True}
    answer = {"tables": [{"catalog": table.catalog, "schema": table.schema, "table": table.table}
                         for table in sorted(tables, key=lambda t: (t.catalog or "", t.schema or "", t.table))],
              "ruled": ruled}
    return dict(TOO_LARGE) if _size(answer) > MAX_ANSWER_BYTES else answer


def _plain_text(sql: str, database: Any) -> bool:
    """Whether the database's own template processor reads `sql` as text and nothing more: its environment parses it
    (never renders it) to `_PLAIN_TEXT_NODES` alone. A processor with no environment, and a text it cannot parse, are
    not plain text."""
    from jinja2.exceptions import TemplateError
    from superset.jinja_context import get_template_processor

    env = getattr(get_template_processor(database=database), "env", None)
    if env is None:
        return False
    try:
        pending = [env.parse(sql)]
    except TemplateError:
        return False
    while pending:
        node = pending.pop()
        if type(node).__name__ not in _PLAIN_TEXT_NODES:
            return False
        pending.extend(node.iter_child_nodes())
    return True


@writes._answering("session_binding", REQUESTS)
def session_binding(found: dict) -> dict:
    """Whether the session Superset opens on the database for the caller, as `execute_sql` opens one for a statement in
    `schema`, logs in as `schema`, keeps it as its current schema and reached `service`, each as Oracle stores it:
    `{"bound": true}` or `{"bound": false}`, and never a value the session read.

    The database is found as `table_rules` finds one, through Superset's own `DatabaseDAO` filter: a database the
    caller may not see, or that does not exist, is answered `{"not_found": "database"}`, and one whose backend is not
    Oracle `{"refused": "backend"}`; on neither is anything run. Otherwise the tool runs `SESSION_SQL`, and nothing the
    caller sends, on the connection rc2's executor opens for the caller (`SQLExecutor._execute_statements`):
    `get_raw_connection` with the database's default catalog and the schema as Superset shows it (its dialect's
    `normalize_name`), so the caller's own login where the database impersonates its users, through the engine spec's
    `execute`. It reads no table of the caller's and no row of data.

    A session that cannot be read (no connection, the statement failing, an answer other than one row of three
    values) is answered `{"unread": true}`, with no message: what failed is logged here by its kind alone."""
    from superset.daos.database import DatabaseDAO

    database = DatabaseDAO.find_by_id(found["database_id"])
    if database is None:
        return writes._not_found("database")
    if database.backend != ORACLE:
        return {"refused": "backend"}
    try:
        shown = database.get_dialect().normalize_name(found["schema"])
        with database.get_raw_connection(catalog=database.get_default_catalog(), schema=shown) as connection:
            with contextlib.closing(connection.cursor()) as cursor:
                database.db_engine_spec.execute(cursor, SESSION_SQL, database)
                rows = [tuple(row) for row in cursor.fetchall()]
    except Exception as exc:  # any failure to read the session is answered as one, never raised  # noqa: BLE001
        logger.warning("session_binding could not read the session on database %s (%s)", found["database_id"],
                       type(exc).__name__)
        return {"unread": True}
    if len(rows) != 1 or len(rows[0]) != 3:
        return {"unread": True}
    return {"bound": session_bound(rows[0], service=found["service"], schema=found["schema"])}


def session_bound(row: tuple, *, service: str, schema: str) -> bool:
    """Whether `row`, `SESSION_SQL`'s (login user, service, current schema), logs in as `schema`, keeps it as its
    current schema and reached `service`, each compared exactly, as Oracle stores it."""
    user, reached, current = row
    return user == schema and current == schema and reached == service


@writes._answering("catalogue_read", REQUESTS)
def catalogue_read(found: dict) -> dict:
    """One kind of the catalogue of `schema` (as Oracle stores it) in the database's Oracle data dictionary, as the
    caller's session sees it: `{"rows": [[...], ...], "more": <whether rows are left>}`, the rows in order
    (`catalogue_rows`), those after the row `after` names where it is given, as many as the answer holds
    (`catalogue_page`). The caller sends no statement: each kind runs fixed statements, every value a bind; the
    synonyms are read for the `names` asked alone, which that kind takes and no other.

    The database is found as `session_binding` finds one: a database the caller may not see, or that does not exist,
    is answered `{"not_found": "database"}`, and one whose backend is not Oracle `{"refused": "backend"}`; on neither
    is anything run. Otherwise the statements run on the connection rc2's executor opens for the caller, as
    `session_binding`'s does (the database's default catalog, the schema as Superset shows it), so as the caller's own
    login where the database impersonates its users: through the cursor's own `execute(sql, binds)`, where
    `session_binding`, which binds nothing, goes through the engine spec's `execute`, which takes no binds. The
    session's login (`LOGIN_SQL`) is read first, and a schema it does not log in as is answered `{"refused": "schema"}`
    with nothing else run: the tool reads no other schema's catalogue. A virtual column is answered only for a table
    Superset's own access check lets the caller read (`_readable_by_caller`). An `after` of another width than the
    kind's rows, and `names` given with any kind but the synonyms or left out of theirs, are refused as a request.

    A catalogue that cannot be read (no connection, a statement failing, a value other than text) is answered
    `{"unread": true}`, with no message: what failed is logged here by its kind alone."""
    after, kind, names, calls = found["after"], found["kind"], found["names"], found["calls"]
    if after is not None and len(after) != CATALOGUE_KINDS[kind]:
        return {"refused": "request", "field": "after"}
    if (names is None) == (kind == "synonyms"):
        return {"refused": "request", "field": "names"}
    if (calls is None) == (kind == "qualified"):
        return {"refused": "request", "field": "calls"}
    from superset.daos.database import DatabaseDAO

    database = DatabaseDAO.find_by_id(found["database_id"])
    if database is None:
        return writes._not_found("database")
    if database.backend != ORACLE:
        return {"refused": "backend"}
    try:
        shown = database.get_dialect().normalize_name(found["schema"])
        with database.get_raw_connection(catalog=database.get_default_catalog(), schema=shown) as connection:
            with contextlib.closing(connection.cursor()) as cursor:
                def rows(sql: str, **binds: Any) -> list[tuple]:
                    cursor.execute(sql, binds)
                    return [tuple(row) for row in cursor.fetchall()]

                if rows(LOGIN_SQL) != [(found["schema"],)]:
                    return {"refused": "schema"}
                read = catalogue_rows(rows, kind, found["schema"], names=names, calls=calls,
                                      readable=_readable_by_caller(database, shown))
    except Exception as exc:  # any failure to read the catalogue is answered as one, never raised  # noqa: BLE001
        logger.warning("catalogue_read could not read the %s of database %s (%s)", kind, found["database_id"],
                       type(exc).__name__)
        return {"unread": True}
    return catalogue_page(read, after)


def _readable_by_caller(database: Any, shown_schema: str):
    """Whether Superset's own access check lets the caller read a table of the schema, by its name as Oracle stores
    it: `security_manager.raise_for_access` of the table, with rc2's strict scoping (`force_dataset_match`), the check
    `execute_sql` makes of each table a statement it runs reads. So the caller has the database, or is granted (or
    edits) a dataset of the table; the table named as Superset shows it (its dialect's `normalize_name`), in the schema
    as Superset shows it and the database's default catalog, as `execute_sql` qualifies a table its statement names
    bare. Not `can_access_table`, which also takes a schema's or a catalog's access in place of a dataset: `execute_sql`
    does not."""
    from superset.exceptions import SupersetSecurityException
    from superset.sql.parse import Table

    security = writes._security()
    normalize = database.get_dialect().normalize_name
    catalog = database.get_default_catalog()

    def readable(stored: str) -> bool:
        try:
            security.raise_for_access(database=database, table=Table(normalize(stored), shown_schema, catalog),
                                      force_dataset_match=True)
        except SupersetSecurityException:
            return False
        return True

    return readable


def catalogue_rows(rows, kind: str, owner: str, *, names: list[str] | None = None,
                   calls: list[list[str]] | None = None, readable=None) -> list[tuple[str, ...]]:
    """Every row of `kind` for the schema `owner` (as Oracle stores it), each once, in order, every value a text:
    `rows(sql, **binds)` runs one statement and returns its rows. Raises `ValueError` for a value that is not text.

    - `functions`: the names direct mode's `user_functions` reads of the schema itself, its standalone functions,
      object types and operators, and its packages' members.
    - `synonyms`: for each of `names` that names a synonym of the schema or PUBLIC, what an unqualified call of it
      reaches (`synonyms_reaching`): `(name, "function")`, or `(name, "link")` where it cannot be followed to a function
      or anything else.
    - `qualified`: for each of `calls`, a call of two or three parts as Oracle stores them, what it reaches
      (`qualified_reaches`): `(part, part, part or "", "function" | "oracle" | "link" | "placed")`, one row for every
      call.
    - `stored_virtual_columns`: `(table, column, expression)` for each, the names as Oracle stores them and an
      expression the dictionary holds none of as empty text, as direct mode's `virtual_columns` answers them; only
      those of tables `readable(name)` answers True for, each table asked once (every table, where `readable` is
      None)."""
    if kind == "functions":
        found = {(name,) for (name,) in rows(FUNCTIONS_SQL, owner=owner)}
    elif kind == "synonyms":
        found = set(synonyms_reaching(rows, owner, names or []))
    elif kind == "qualified":
        maintained = _oracle_maintained(rows)
        found = {(*call, *[""] * (3 - len(call)), qualified_reaches(rows, owner, tuple(call), maintained))
                 for call in calls or []}
    elif kind == "stored_virtual_columns":
        asked: dict[str, bool] = {}
        found = set()
        for table, column, expression in rows(VIRTUAL_COLUMNS_SQL, owner=owner):
            if readable is not None and table not in asked:
                asked[table] = readable(table)
            if readable is None or asked[table]:
                found.add((table, column, expression or ""))
    else:
        raise ValueError("not a kind of catalogue")
    if not all(isinstance(value, str) for row in found for value in row):
        raise ValueError("a catalogue value that is not text")
    return sorted(found)


def catalogue_page(read: list[tuple[str, ...]], after: list[str] | None) -> dict:
    """`read`'s rows after the row `after` (all of them where it is None), as many, in order, as keep the answer within
    `MAX_ANSWER_BYTES`, and whether rows are left after them. A row that does not fit on its own is answered
    `{"too_large": True}`. Measured as sent: each row's JSON text and the separator before it, on the answer's
    envelope with `more` at its longer spelling, so the answer sent is never larger."""
    left = [row for row in read if after is None or row > tuple(after)]
    size = _size({"rows": [], "more": False})
    kept = 0
    for row in left:
        size += _size(list(row)) + (2 if kept else 0)
        if size > MAX_ANSWER_BYTES:
            break
        kept += 1
    if left and not kept:
        return dict(TOO_LARGE)
    return {"rows": [list(row) for row in left[:kept]], "more": kept < len(left)}


def synonyms_reaching(rows, owner: str, names: list[str]) -> list[tuple[str, str]]:
    """For each of `names` (folded to lower case, as an unquoted call names a function) that names a synonym of the
    schema `owner` or a PUBLIC one, what an unqualified call of it reaches from a session whose user and current schema
    is `owner`, as Oracle resolves the name, a hop at a time (`_reaches`): `(name, "function")` or `(name, "link")`.
    A name that names a synonym of nothing a call runs (a table, Oracle's own package through PUBLIC) has no row, and
    nor has one no such synonym has.

    The candidates are found by name, folded, as direct mode's per-name answer finds them (`CANDIDATES_SQL`); folding
    over-collects (a quoted mixed-case synonym an unquoted call cannot reach), which can only add a refusal. Every hop
    after is by the name as Oracle stores it. Oracle's own schemas are read only where a chain is followed through a
    PUBLIC synonym."""
    folded = sorted({name.lower() for name in names})
    binds = {f"n{index}": name for index, name in enumerate(folded)}
    candidates = rows(CANDIDATES_SQL.format(names=", ".join(f":{bind}" for bind in binds)), owner=owner, **binds)
    maintained = _oracle_maintained(rows)
    found = set()
    # Each answered by its name as Oracle lowers it (`lower(object_name)`), the name asked.
    for stored, lowered in sorted({(name, low) for _, name, low in candidates}):
        reaches = _reaches(rows, owner, stored, maintained)
        if reaches is not None:
            found.add((lowered, reaches))
    return sorted(found)


def _oracle_maintained(rows):
    """The schemas Oracle maintains, as stored, read once, on the first question that needs them."""
    read: list[set[str]] = []

    def maintained() -> set[str]:
        if not read:
            read.append({user for (user,) in rows(ORACLE_MAINTAINED_SQL)})
        return read[0]

    return maintained


def oracle_member_allowed(owner: str, holder: str, member: str) -> bool:
    """Whether `ORACLE_ALLOWED` names `member` of the package or type `holder` that `owner` owns, all as stored."""
    return any(fnmatch.fnmatchcase(member, pattern) for pattern in ORACLE_ALLOWED.get((owner, holder), ()))


def _walk(rows, login: str, owner: str, stored: str) -> tuple:
    """Where the name `stored`, read in schema `owner` by a session whose user is `login`, ends, as Oracle resolves a
    schema-level name: the schema's object or private synonym of it; each synonym followed to its target; and a name
    the session user's own schema holds nothing of (every object there is listed, so a name missing is missing) taken
    from PUBLIC's synonym of it, as Oracle takes it.

    `("object", its owner, its name, its types, whether the chain went through PUBLIC)` where an object ends it;
    `("nothing",)` where nothing answers the name at all, in `owner` or PUBLIC; `("link",)` where the chain cannot be
    followed to its end: a hop over a database link, which is never resolved; a cycle; a synonym whose target nothing
    answers; and a name in a schema other than the session user's that the session's dictionary lists nothing for."""
    at_owner, name, through_public, hopped, seen = owner, stored, None, False, set()
    while (at_owner, name) not in seen:
        seen.add((at_owner, name))
        hop = rows(HOP_SQL, owner=at_owner, name=name)
        if hop:
            target_owner, target, link = hop[0]
            if link is not None:
                return ("link",)
            through_public = bool(through_public)
            at_owner, name, hopped = target_owner or at_owner, target, True
            continue
        types = {kind for (kind,) in rows(OBJECT_SQL, owner=at_owner, name=name)}
        if types:
            return ("object", at_owner, name, types, bool(through_public))
        if at_owner == login:
            through_public = True if through_public is None else through_public
            at_owner = "PUBLIC"
            continue
        return ("nothing",) if at_owner == "PUBLIC" and not hopped else ("link",)
    return ("link",)


def _reaches(rows, owner: str, stored: str, oracle_maintained) -> str | None:
    """What an unqualified call of the name `stored` reaches from a session whose user and current schema is `owner`
    (`_walk`): `function` where it ends at code a call runs, an object of a type that is not data (`_DATA_TYPES`: an
    object type's constructor and an operator's function among them), in any schema for a chain the schema's own
    synonym starts, and outside Oracle's own schemas for one PUBLIC's starts, as direct mode counts them; None where it
    ends at data, or at Oracle's own code through PUBLIC; `link` where it cannot be followed to its end, or nothing
    answers it, so a call naming it is refused. The candidates are found by names folded as an unquoted call folds
    them; each hop compares names as Oracle stores them."""
    end = _walk(rows, owner, owner, stored)
    if end[0] != "object":
        return "link"
    _, at_owner, _, types, through_public = end
    if types <= _DATA_TYPES:
        return None
    return None if through_public and at_owner in oracle_maintained() else "function"


def _member_of(holder: tuple, member: str, oracle_maintained) -> str:
    """What a call of `member` of the object `holder` (a `_walk` end) reaches: `placed` for a member of Oracle's own
    package or type that `ORACLE_ALLOWED` names, `oracle` for any other member of Oracle's own, `function` for a member
    of a user's, `link` for an object no member of which a call can name (a table, a function)."""
    _, owner, name, types, _ = holder
    if not types & _MEMBER_HOLDERS:
        return "link"
    if owner in oracle_maintained():
        return "placed" if oracle_member_allowed(owner, name, member) else "oracle"
    return "function"


def qualified_reaches(rows, owner: str, parts: tuple[str, ...], oracle_maintained) -> str:
    """What a call of `parts` (two or three, each as Oracle stores it) reaches from a session whose user and current
    schema is `owner`, as Oracle reads a qualified call; mnemiq's own reading (`mnemiq.adapters.oracle`), step for step.

    Two parts: the qualifier first as a schema-level name (`_walk`), whose member the call is where it names a package
    or an object type (`_member_of`); else, where nothing answers it, as a schema, the call being that schema's
    function, type or operator. Three parts: a schema (a first part that names nothing else), its package or type, a
    member. `function` where the call runs a user's code; `oracle` where it runs Oracle's own, other than what
    `ORACLE_ALLOWED` names. `placed` where it runs none of that: an allowed member, data, or nothing at all in the
    session user's own schema. `link` where it cannot be placed: a chain over a database link or that cannot be
    followed to its end, a qualifier naming anything else, a name in another schema the session's dictionary lists
    nothing for, and a call of more parts."""
    if len(parts) == 2:
        qualifier, name = parts
        holder = _walk(rows, owner, owner, qualifier)
        if holder[0] == "link":
            return "link"
        if holder[0] == "object":
            return _member_of(holder, name, oracle_maintained)
        end = _walk(rows, owner, qualifier, name)
        if end[0] == "link":
            return "link"
        if end[0] == "nothing" or end[3] <= _DATA_TYPES:
            return "placed"
        return "oracle" if end[1] in oracle_maintained() else "function"
    if len(parts) == 3:
        schema, holder_name, member = parts
        if _walk(rows, owner, owner, schema)[0] != "nothing":
            return "link"
        holder = _walk(rows, owner, schema, holder_name)
        if holder[0] == "link":
            return "link"
        if holder[0] == "nothing":
            return "placed"
        return _member_of(holder, member, oracle_maintained)
    return "link"


def _table_rules_answer(names: list[str], applies) -> dict:
    return {"tables": [{"table": name, "applies": applies(name)} for name in names]}

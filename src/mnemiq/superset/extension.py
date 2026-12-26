"""The names of the extension's tools, and the one way to call them.

mnemiq's Superset extension registers its tools on Superset's MCP service under `TOOL_PREFIX`. A Superset that does not
have the extension installed does not say so: rc2's MCP service masks the not-found error, and the client receives only
`Internal error in <tool>: An unexpected error occurred. Error ID: <id>. ...`
(`GlobalErrorHandlerMiddleware._handle_error` in `superset/mcp_service/middleware.py`), the same text an unexpected
exception inside an installed tool produces. Superset's default tool search hides tools from `tools/list`, so the list
cannot settle it either. `require_extension` settles it by one call of a probe: `dataset_metrics` with no datasets, which
the installed extension answers with an empty list and never fails on. `call_tool` asks it once a call fails that way.

A build needs more than an extension: it needs one that makes every object a build makes, which an older one does not.
`require_build_tools` asks for that, and for every other tool a build calls on its dialect, before a build is planned
(`ExtensionOutdated`), and `require_table_rules` and
`require_tables_read` ask for the extension's `table_rules` and `tables_read`, which every statement Superset mode
sends needs, a read of PostgreSQL's catalogue aside.

On Oracle the catalogue the guards read live on every request, the functions a schema defines, what the names a
statement calls reach through a synonym, and its virtual columns, is read through the extension's `catalogue_read`
(`catalogue_read` here), never through `execute_sql`: Superset's access check refuses Oracle's data dictionary views to a person granted
datasets rather than the database, since no dataset of theirs names them, and the tool runs fixed statements on the
connection `execute_sql` opens for the person, taking no statement from the caller.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from enum import Enum
from typing import NamedTuple

from mnemiq.superset.binding import ConnectionNotBound
from mnemiq.superset.client import (
    SupersetDenied,
    SupersetPermissionDenied,
    SupersetRefusal,
    SupersetToolError,
    SupersetUnavailable,
)
from mnemiq.superset.settings import superset_dialect

__all__ = ["CATALOGUE_KINDS", "CatalogueUnread", "DATASET_METRICS_BATCH", "EXTENSION_TOOLS", "PRESENCE_PROBE",
           "ExtensionMissing", "ExtensionOutdated", "SessionAnswer", "TABLE_RULES_BATCH", "TABLES_READ_ANSWER_BYTES",
           "TOOL_PREFIX", "call_tool", "catalogue_read", "dashboard_editorship", "dataset_metrics",
           "require_build_tools", "require_extension", "require_table_rules", "require_tables_read",
           "row_rule_applies", "session_binding", "table_rules_apply", "tables_read", "TablesRead", "tool_not_offered"]

logger = logging.getLogger(__name__)

TOOL_PREFIX = "extensions.agenticfabriq.mnemiq."

# The base name of every tool the extension offers; the single source the client and the test fake build names from.
EXTENSION_TOOLS = ("create_dashboard", "create_dataset", "create_chart", "patch_chart", "add_saved_metric",
                   "delete_dataset", "set_dataset_sql", "set_layout", "dataset_metrics", "editors_of", "get_layout",
                   "row_rules", "table_rules", "tables_read", "session_binding", "catalogue_read")

# The most dataset ids one `dataset_metrics` call takes: the extension refuses a request naming more
# (`reads.MAX_DATASETS` in the extension).
DATASET_METRICS_BATCH = 20
# The most table names one `table_rules` call takes: the extension refuses a request naming more
# (`reads.MAX_TABLES` in the extension).
TABLE_RULES_BATCH = 50
# The most bytes of JSON text `tables_read` answers in; a larger answer is answered `{"too_large": true}`
# (`reads.MAX_ANSWER_BYTES` in the extension).
TABLES_READ_ANSWER_BYTES = 40_000
# The kinds of catalogue the extension's `catalogue_read` reads, each with the width of its rows (`reads.CATALOGUE_KINDS`
# in the extension): a schema's functions (a name), what a name asked reaches through a synonym (the name, and
# `function`, or `link` for one a call naming it is refused for), what a qualified call asked reaches (its two or three
# parts as Oracle stores them, a third left empty for a call of two, and `function`, `oracle`, `link` or `placed`), and
# its virtual columns (a table and a column, each as Oracle stores it, and its expression).
CATALOGUE_KINDS = {"functions": 1, "synonyms": 2, "qualified": 4, "stored_virtual_columns": 3}
# What a synonym row says it reaches, and what a qualified call's does: `oracle` Oracle's own code that mnemiq does not
# allow, `placed` no code a call is refused for.
_REACHES = frozenset({"function", "link"})
_QUALIFIED_REACHES = frozenset({"function", "oracle", "link", "placed"})
# The most names one `catalogue_read` of the synonyms takes (`reads.MAX_CALLED_NAMES` in the extension).
MAX_CALLED_NAMES = 100

# The probe, which the installed extension answers with an empty list and never fails on, without touching Superset.
PRESENCE_PROBE = ("dataset_metrics", {"dataset_ids": []})
# The build's probe: the extension's own create of a dataset, which a build sends and an older extension lacks. This
# one refuses an empty request as a request it cannot read, before it touches Superset.
_BUILD_PROBE = "create_dataset"
_MASKED = "An unexpected error occurred"


class ExtensionMissing(RuntimeError):
    """Superset does not offer the extension's tools. mnemiq's own sentence is the message; what Superset said is in
    `.detail` only."""

    def __init__(self, tool: str, *, detail: str = "") -> None:
        super().__init__(self._said(tool))
        self.detail = detail

    @staticmethod
    def _said(tool: str) -> str:
        return f"Superset does not offer mnemiq's extension tool {tool}: the extension is not installed there"


class ExtensionOutdated(ExtensionMissing):
    """Superset offers the extension, but one older than this mnemiq, without a tool `needed_by` calls (a build, by
    default). Answered as a missing extension is, with its own sentence; what Superset said is in `.detail` only."""

    def __init__(self, tool: str, *, detail: str = "", needed_by: str = "a build") -> None:
        self.needed_by = needed_by
        super().__init__(tool, detail=detail)

    def _said(self, tool: str) -> str:
        return (f"Superset's mnemiq extension is older than this mnemiq and does not offer {tool}, which "
                f"{self.needed_by} calls: update the extension installed there")


def _is_not_offered(tool: str, failure: SupersetToolError) -> bool:
    """Whether `failure` reads as Superset not having `tool`: the masked internal error that names it, or an explicit
    unknown-tool error."""
    message = failure.detail.removeprefix("Error: ")
    return message.startswith(f"Internal error in {tool}: {_MASKED}") or "unknown tool" in message.lower()


def tool_not_offered(base: str, failure: SupersetToolError) -> bool:
    """Whether `failure`, of a call of the extension's tool `base` that `call_tool` raised once the extension's own
    probe answered, reads as Superset not offering that tool: an extension older than it."""
    return _is_not_offered(TOOL_PREFIX + base, failure)


def require_extension(client) -> None:
    """Return when Superset offers the extension's tools, as the client's caller sees them; raise `ExtensionMissing`
    when it does not. One call, of the probe. Any other failure is raised as the client raised it."""
    probe, request = TOOL_PREFIX + PRESENCE_PROBE[0], PRESENCE_PROBE[1]
    try:
        client.call(probe, dict(request))
    except SupersetToolError as failure:
        if _is_not_offered(probe, failure):
            raise ExtensionMissing(probe, detail=failure.detail) from None
        raise


# The extension's tools a build calls, probed before it is planned (`require_build_tools`): its creates (probed by
# `create_dataset`), the plan check's `table_rules` and `tables_read`, which every statement sent is held to, on either
# dialect; on Oracle also `session_binding`, which every request asks first, and `catalogue_read`, which the guards
# read the functions and virtual columns through for every statement a build decides. Not `set_dataset_sql`
# (extension 0.4.0), which a build onto a dashboard rewrites earlier builds' virtual datasets with where Superset offers
# it, and leaves them as built where it does not (`builder._fence_made_datasets`).
_BUILD_TOOLS = (_BUILD_PROBE, "table_rules", "tables_read")
_ORACLE_BUILD_TOOLS = ("session_binding", "catalogue_read")


def require_build_tools(client, *, dialect: str | None = None) -> None:
    """Return when Superset offers the extension's tools a build calls on `dialect` (Superset mode's, by default), as
    the client's caller sees them: one call of each, an empty request, which this extension refuses
    (`{"refused": ...}`) without touching Superset; `create_dataset` first. A Superset that does not offer one is asked
    the extension's own probe: with no extension at all, `ExtensionMissing`; with one, it is older than this mnemiq
    (`ExtensionOutdated`, naming the tool). Any answer other than the refusal raises `SupersetToolError`, and any other
    failure is raised as the client raised it."""
    oracle = (superset_dialect() if dialect is None else dialect) == "oracle"
    for base in _BUILD_TOOLS + (_ORACLE_BUILD_TOOLS if oracle else ()):
        _require_tool(client, base, needed_by="a build")


def require_table_rules(client, *, ahead: Callable[[], None] | None = None) -> None:
    """Return when Superset offers the extension's `table_rules` (extension 0.3.0 and later), as `require_build_tools`
    asks for a build's tools: one call of it with an empty request, which it refuses without touching Superset, and
    `ExtensionMissing` or `ExtensionOutdated` when Superset does not offer it. `ahead`, where given, is read before the
    presence probe that may follow the call, and what it raises is raised as itself."""
    _require_tool(client, "table_rules", needed_by="Superset mode", ahead=ahead)


def require_tables_read(client, *, ahead: Callable[[], None] | None = None) -> None:
    """Return when Superset offers the extension's `tables_read` (extension 0.3.0 and later), as `require_table_rules`
    asks for `table_rules`, `ahead` included."""
    _require_tool(client, "tables_read", needed_by="Superset mode", ahead=ahead)


def _require_tool(client, base: str, *, needed_by: str, ahead: Callable[[], None] | None = None) -> None:
    tool = TOOL_PREFIX + base
    try:
        answer = client.call(tool, {})
    except SupersetToolError as failure:
        if not _is_not_offered(tool, failure):
            raise
        if ahead is not None:
            ahead()
        require_extension(client)
        raise ExtensionOutdated(tool, detail=failure.detail, needed_by=needed_by) from None
    if not (isinstance(answer, dict) and "refused" in answer):
        raise SupersetToolError(f"the extension's {base} did not refuse an empty request", detail=str(answer)[:200])


def call_tool(client, base: str, request: dict, *, before_call: Callable[[], None] | None = None) -> dict:
    """Call the extension's tool `base` as the client's caller. Raises `ExtensionMissing` when Superset does not offer
    it; any other failure is raised as the client raised it. `before_call` runs before the call, and again before the
    probe that may follow it (a build renews its lease there)."""
    tool = TOOL_PREFIX + base
    if before_call is not None:
        before_call()
    try:
        return client.call(tool, request)
    except SupersetToolError as failure:
        if not _is_not_offered(tool, failure):
            raise
        original = failure
    if before_call is not None:
        before_call()
    try:
        require_extension(client)
    except ExtensionMissing:
        raise ExtensionMissing(tool, detail=original.detail) from None
    except SupersetToolError:
        pass  # the probe failed for its own reason: the tool's failure is what is raised
    raise original


def dataset_metrics(client, dataset_ids: tuple[int, ...]) -> list[dict]:
    """The extension's saved metrics of these datasets, each `{dataset_id, metrics: [...]}`, asked
    `DATASET_METRICS_BATCH` datasets a call, in order. A dataset the caller cannot access is absent, and so is one
    an answer leaves out for any other reason: a caller reads an absent dataset's metrics as unknown."""
    found: list[dict] = []
    ids = list(dataset_ids)
    for start in range(0, len(ids), DATASET_METRICS_BATCH):
        answer = call_tool(client, "dataset_metrics", {"dataset_ids": ids[start:start + DATASET_METRICS_BATCH]})
        found.extend(answer.get("datasets") or [])
    return found


def dashboard_editorship(client, dashboard_id: int, *, before_call: Callable[[], None] | None = None) -> dict | None:
    """Whether the caller edits the dashboard, as the extension's `editors_of` answers it: `{dashboard_id, is_editor,
    editors}` (the editors as labels, for the person's panel only), `{dashboard_id, is_editor, too_large}` when the
    labels were too many to send, or None when the caller may not read the dashboard or it does not exist.
    `before_call` is `call_tool`'s."""
    answer = call_tool(client, "editors_of", {"dashboard_ids": [dashboard_id]}, before_call=before_call)
    entries = answer.get("dashboards") if isinstance(answer, dict) else None
    if not isinstance(entries, list):
        raise SupersetToolError("the extension's editors_of answered no list of dashboards", detail=str(answer)[:200])
    return next((entry for entry in entries if isinstance(entry, dict) and entry.get("dashboard_id") == dashboard_id),
                None)


def row_rule_applies(client, dataset_id: int) -> bool | None:
    """Whether a row rule applies to the caller on the dataset, as the extension's `row_rules` answers it, read
    strictly: the answer must be exactly `{"datasets": [...]}` holding at most this one entry, exactly
    `{"dataset_id": <this id>, "applies": <a boolean>}`. None where mnemiq cannot tell: anything else (a refusal or a
    size cut beside it, a malformed or repeated entry, an entry for another dataset, an entry saying more), a dataset
    left out, or a failure of the call, which is logged. A refusal of the caller is raised, as the client raises it.

    The one reading of `row_rules`, for the value check of a chart on a dataset the build made."""
    try:
        answer = client.call(TOOL_PREFIX + "row_rules", {"dataset_ids": [dataset_id]})
    except (SupersetUnavailable, SupersetToolError) as failure:
        logger.warning("the extension's row_rules for dataset %s failed: %s", dataset_id, failure)
        return None
    entries = answer.get("datasets") if isinstance(answer, dict) and set(answer) == {"datasets"} else None
    if not isinstance(entries, list) or len(entries) != 1:
        return None
    [entry] = entries
    if not isinstance(entry, dict) or set(entry) != {"dataset_id", "applies"} \
            or type(entry["dataset_id"]) is not int or entry["dataset_id"] != dataset_id \
            or not isinstance(entry["applies"], bool):
        return None
    return entry["applies"]


def table_rules_apply(client, *, database_id: int, schema: str, tables: Sequence[str],
                      raise_unavailable: bool = False,
                      ahead: Callable[[], None] | None = None) -> dict[str, bool | None]:
    """Whether a row rule applies to the caller on each of `tables`, each name in Superset's spelling, in `schema` (in
    Superset's spelling too) on the database, as the extension's `table_rules` answers it: Superset's own lookup of
    the rules a statement reading the table takes. Asked `TABLE_RULES_BATCH` names a call, each name once, in order;
    no call for no name.

    Each answer is read strictly: it must be exactly `{"tables": [...]}` holding one entry for each name the call
    asked, in the order asked, each exactly `{"table": <that name>, "applies": <a boolean>}`. Every name of a call is
    None, where mnemiq cannot tell, when its answer is anything else (a database the caller cannot see, a size cut, a
    refusal, an entry left out, repeated, out of order, for another table or saying more) or the call fails, which is
    logged: an extension older than the tool fails it. With `raise_unavailable`, a call Superset did not answer
    (`SupersetUnavailable`) is raised instead, as the client raises it: Superset not answering is not an answer mnemiq
    cannot read. A refusal of the caller's roles or scopes for the tool itself (`SupersetPermissionDenied`) reads
    as cannot tell; any other refusal of the caller is raised, as the client raises it. `ahead`, where given, is read
    before each call, and what it raises (a statement the turn now withholds) is raised as itself."""
    names = list(dict.fromkeys(tables))
    found: dict[str, bool | None] = {}
    for start in range(0, len(names), TABLE_RULES_BATCH):
        asked = names[start:start + TABLE_RULES_BATCH]
        if ahead is not None:
            ahead()
        found.update(zip(asked, _table_rules(client, database_id, schema, asked, raise_unavailable), strict=True))
    return found


def _table_rules(client, database_id: int, schema: str, asked: list[str],
                 raise_unavailable: bool = False) -> list[bool | None]:
    """One call's answers for `asked`, in order, read as `table_rules_apply` reads them."""
    unknown: list[bool | None] = [None] * len(asked)
    tool = TOOL_PREFIX + "table_rules"
    try:
        answer = client.call(tool, {"database_id": database_id, "schema": schema, "tables": asked})
    except SupersetPermissionDenied:
        # The caller's roles, or a scoped key's or token's scopes, lack the tool's own permission (Dataset read): mnemiq
        # cannot tell. Every table is then fenced; the request's probe of the tool (`require_table_rules`) is refused the
        # same way, and a request that sends a statement ends there. On PostgreSQL, mnemiq's own read of the catalogue asks no
        # probe.
        _log_once("permission", "Superset's roles or scopes for this caller do not permit the mnemiq extension's "
                                "table_rules (it needs superset:dataset:read): mnemiq cannot tell where a row rule "
                                "applies, so it sends no statement but, on PostgreSQL, its own read of the catalogue; "
                                "logged once for this process")
        return unknown
    except (SupersetUnavailable, SupersetToolError) as failure:
        if raise_unavailable and isinstance(failure, SupersetUnavailable):
            raise
        if isinstance(failure, SupersetToolError) and _is_not_offered(tool, failure):
            _log_once("not_offered", "Superset does not offer the mnemiq extension's table_rules (no extension, or "
                                     "one older than 0.3.0): mnemiq cannot tell where a row rule applies, so it "
                                     "sends no statement but, on PostgreSQL, its own read of the catalogue; logged once "
                                     "for this process")
        else:
            logger.warning("the extension's table_rules for %d tables failed: %s", len(asked), failure)
        return unknown
    entries = answer.get("tables") if isinstance(answer, dict) and set(answer) == {"tables"} else None
    if not isinstance(entries, list) or len(entries) != len(asked):
        return unknown
    for entry, name in zip(entries, asked, strict=True):
        if not isinstance(entry, dict) or set(entry) != {"table", "applies"} or entry["table"] != name \
                or not isinstance(entry["applies"], bool):
            return unknown
    return [entry["applies"] for entry in entries]


# What this process has logged once of `table_rules` not answering for a caller: Superset not offering it, or the
# caller's roles or scopes not permitting it. Every request asks it again, on PostgreSQL mnemiq's own read of the
# catalogue among them, so it is logged once, not for every statement.
_LOGGED_ONCE: set[str] = set()
_LOGGED_ONCE_LOCK = threading.Lock()


def _log_once(kind: str, message: str) -> None:
    with _LOGGED_ONCE_LOCK:
        if kind in _LOGGED_ONCE:
            return
        _LOGGED_ONCE.add(kind)
    logger.warning(message)


# One table as `tables_read` answers it: its catalog and schema (each a name, or None), and its name.
ReadTable = tuple[str | None, str | None, str]


class TablesRead(NamedTuple):
    """What the extension's `tables_read` answers of one statement: the tables Superset's access check reads in it,
    and `ruled`, the statement as Superset would run it were a row rule to apply to every one of them."""

    tables: frozenset[ReadTable]
    ruled: str


def tables_read(client, *, database_id: int, schema: str, sql: str) -> TablesRead | None:
    """The tables Superset's own access check reads in `sql`, one statement, as the extension's `tables_read` answers
    as the caller, each `(catalog, schema, table)` as Superset qualifies a table it applies row rules to (the schema
    `schema`, in Superset's spelling, and the database's default catalog, where the statement names none of its own),
    and the statement as Superset would run it were a rule to apply to every one of them (`ruled`).

    Read strictly: the answer must be exactly `{"tables": [...], "ruled": <text>}`, each entry exactly `{"catalog",
    "schema", "table"}`, the table a name and the catalog and schema each a name or null, the rendering a text. An entry
    whose table is the empty text, Superset's reading of a source with no name (a function in FROM, as
    `generate_series(1, 3)`), names no table, and is left out. None, where mnemiq cannot tell, for anything else (a
    text Superset cannot read as one statement, a size cut, a refusal, a malformed entry, an entry saying more) and for
    a tool error, which is logged: an extension older than the tool fails it. A database Superset does not show the
    caller (`{"not_found": "database"}`) raises `SupersetDenied`, as `catalogue_read` reads it: no statement could be
    sent there. Superset not answering (`SupersetUnavailable`) and a refusal of the caller are raised, as the client
    raises them."""
    try:
        answer = client.call(TOOL_PREFIX + "tables_read", {"database_id": database_id, "schema": schema, "sql": sql})
    except SupersetToolError as failure:
        logger.warning("the extension's tables_read failed: %s", failure)
        return None
    if answer == {"not_found": "database"}:
        raise SupersetDenied("Superset did not show this person the database Superset mode answers from",
                             detail=f"database {database_id} not found for this person")
    if not isinstance(answer, dict) or set(answer) != {"tables", "ruled"}:
        return None
    entries, ruled = answer["tables"], answer["ruled"]
    if not isinstance(entries, list) or not isinstance(ruled, str) or not ruled.strip():
        return None
    found: set[ReadTable] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"catalog", "schema", "table"}:
            return None
        catalog, read_schema, table = entry["catalog"], entry["schema"], entry["table"]
        if not isinstance(table, str) or not all(part is None or isinstance(part, str) and part
                                                 for part in (catalog, read_schema)):
            return None
        if table:
            found.add((catalog, read_schema, table))
    return TablesRead(frozenset(found), ruled)


class SessionAnswer(Enum):
    """What the extension's `session_binding` answers, read strictly."""

    BOUND = "bound"            # {"bound": true}
    NOT_BOUND = "not bound"    # {"bound": false}
    UNREAD = "unread"          # {"unread": true}, or the tool failing for its own reason
    NOT_ORACLE = "not oracle"  # {"refused": "backend"}
    NOT_SHOWN = "not shown"    # {"not_found": "database"}


# Each answer `session_binding` gives, exactly as it gives it, and what it says.
_SESSION_ANSWERS = (({"bound": True}, SessionAnswer.BOUND), ({"bound": False}, SessionAnswer.NOT_BOUND),
                    ({"unread": True}, SessionAnswer.UNREAD), ({"refused": "backend"}, SessionAnswer.NOT_ORACLE),
                    ({"not_found": "database"}, SessionAnswer.NOT_SHOWN))


def session_binding(client, *, database_id: int, service: str, schema: str) -> SessionAnswer | None:
    """What the extension's `session_binding` says, asked as the client's caller, of the session Superset opens for them
    on the database, as `execute_sql` opens one: whether it logs in as `schema`, keeps it as its current schema and
    reached `service` (both as Oracle stores them), or why it cannot say.

    Read strictly: each `SessionAnswer` only for the answer the tool gives exactly, and None for any other, an answer
    mnemiq cannot read, which is logged. A masked failure of the call is settled as `_require_tool` settles one: the
    tool asked again with an empty request, then the extension's own probe, so an extension without the tool raises
    `ExtensionOutdated` (needed by Superset mode on Oracle) and a Superset without the extension `ExtensionMissing`;
    the tool that is there and failed for its own reason, and any other tool error, is `UNREAD`. Superset not answering
    (`SupersetUnavailable`) and a refusal of the caller are raised, as the client raises them."""
    tool = TOOL_PREFIX + "session_binding"
    try:
        answer = client.call(tool, {"database_id": database_id, "service": service, "schema": schema})
    except SupersetToolError as failure:
        logger.warning("the extension's session_binding failed: %s %s", failure, failure.detail)
        if _is_not_offered(tool, failure):
            _require_tool(client, "session_binding", needed_by="Superset mode on Oracle")
        return SessionAnswer.UNREAD
    for given, kind in _SESSION_ANSWERS:
        if answer == given and type(next(iter(answer.values()))) is type(next(iter(given.values()))):
            return kind
    logger.warning("the extension's session_binding answered %s", str(answer)[:200])
    return None


class CatalogueRefused(SupersetRefusal):
    """An answer of the extension's `catalogue_read` that no retry changes: the database is not an Oracle database in
    Superset, a row of the catalogue is larger than one answer holds, or an answer this mnemiq cannot read. Read as a
    refusal, so the decider reads the source as one it could not ask, never a statement to rewrite, and the request
    ends as it (`SupersetSqlAdapter.terminal_refusal`). The message is mnemiq's sentence; what the tool answered is in
    `.detail`, for the log."""


# mnemiq's sentence for each answer of `catalogue_read` that no retry changes.
_CATALOGUE_NOT_ORACLE = ("Superset is not set up as mnemiq needs: the database MNEMIQ_SUPERSET_DATABASE_ID names is not "
                         "an Oracle database in Superset, so the functions its statements may call cannot be read")
_CATALOGUE_TOO_LARGE = ("an entry of the Oracle schema's catalogue is larger than one answer of Superset's mnemiq "
                        "extension holds, so the functions its statements may call cannot be read")
_CATALOGUE_UNREADABLE = ("Superset's mnemiq extension gave an answer this mnemiq cannot read about the Oracle schema's "
                         "catalogue: an operator checks that the extension and mnemiq are the same release")


class CatalogueUnread(SupersetUnavailable):
    """The extension could not read the catalogue asked (`{"unread": true}`), or its `catalogue_read` failed for its own
    reason: Superset not answering, read as such, so the request is refused and the next one asks again. What failed is
    in the extension's log; `.detail` holds what Superset said, where it said anything."""


# A row of the catalogue as `catalogue_read` answers it: its values, each a text, as wide as its kind's rows.
CatalogueRow = tuple[str, ...]


def catalogue_read(client, *, database_id: int, schema: str, kind: str, after: CatalogueRow | None = None,
                   names: Sequence[str] | None = None,
                   calls: Sequence[Sequence[str]] | None = None) -> tuple[list[CatalogueRow], bool]:
    """One page of the catalogue the extension's `catalogue_read` reads of `schema` (as Oracle stores it) on the
    database, as the client's caller, of one of `CATALOGUE_KINDS`: its rows, after the row `after` where it is given,
    and whether rows are left after them. The request names the database, the schema, the kind, the row a page
    continues after, for the synonyms the names asked about, and for the qualified calls their two or three parts as
    Oracle stores them (at most `MAX_CALLED_NAMES` of either); never a statement.

    Read strictly: the answer must be exactly `{"rows": [...], "more": <a boolean>}`, each row a list of texts as wide
    as the kind's rows, the rows strictly in order and after `after`, and at least one where more are left; a
    synonym's row names one of the names asked and says it reaches a function or a link, and a qualified call's names
    one of the calls asked and says it reaches a function, Oracle's own code mnemiq does not allow (`oracle`), a link or
    no code a call is refused for (`placed`). `{"unread": true}` raises
    `CatalogueUnread`. Every other answer stays the same for any later call, and raises as the refusal it is: a
    session that does not log in as the schema is the person not bound (`ConnectionNotBound`), a database Superset
    does not show them `SupersetDenied`, and one that is not Oracle, a row too large to send, or an answer mnemiq cannot
    read `CatalogueRefused`. A masked failure of the call is settled as `session_binding` settles one: an extension
    without the tool raises `ExtensionOutdated` (needed by Superset mode on Oracle) and a Superset without the extension
    `ExtensionMissing`; the tool that is there and failed for its own reason, and any other tool error, raise
    `CatalogueUnread`. Superset not answering (`SupersetUnavailable`) and a refusal of the caller are raised, as the
    client raises them. So a catalogue that could not be read is never answered as an empty one."""
    tool = TOOL_PREFIX + "catalogue_read"
    request: dict = {"database_id": database_id, "schema": schema, "kind": kind}
    if after is not None:
        request["after"] = list(after)
    if names is not None:
        request["names"] = list(names)
    if calls is not None:
        request["calls"] = [list(call) for call in calls]
    try:
        answer = client.call(tool, request)
    except SupersetToolError as failure:
        logger.warning("the extension's catalogue_read failed: %s %s", failure, failure.detail)
        if _is_not_offered(tool, failure):
            _require_tool(client, "catalogue_read", needed_by="Superset mode on Oracle")
        raise CatalogueUnread(f"Superset's mnemiq extension could not read the {kind} of the schema",
                              detail=failure.detail) from failure
    if answer == {"unread": True} and answer["unread"] is True:
        raise CatalogueUnread(f"Superset's mnemiq extension could not read the {kind} of the schema")
    page = _catalogue_page(answer, kind, after, names, calls)
    if page is not None:
        return page
    logger.warning("the extension's catalogue_read answered %s", str(answer)[:200])
    detail = str(answer)[:200]
    if answer == {"refused": "schema"}:
        raise ConnectionNotBound(f"Superset's session for this person on database {database_id} does not log in as "
                                 f"{schema!r}, as the extension's catalogue_read found")
    if answer == {"not_found": "database"}:
        raise SupersetDenied("Superset did not show this person the database Superset mode answers from",
                             detail=f"database {database_id} not found for this person")
    if answer == {"refused": "backend"}:
        raise CatalogueRefused(_CATALOGUE_NOT_ORACLE, detail=detail)
    if answer == {"too_large": True} and answer["too_large"] is True:
        raise CatalogueRefused(_CATALOGUE_TOO_LARGE, detail=detail)
    raise CatalogueRefused(_CATALOGUE_UNREADABLE, detail=detail)


def _catalogue_page(answer, kind: str, after: CatalogueRow | None, names: Sequence[str] | None,
                    calls: Sequence[Sequence[str]] | None = None) -> tuple[list[CatalogueRow], bool] | None:
    """`answer` as one page of `catalogue_read`'s rows of `kind` after `after`, read as `catalogue_read` reads it, or
    None for anything else: a synonym's row names one of `names` and says it reaches a function or a link, and nothing
    else."""
    width = CATALOGUE_KINDS[kind]
    if not isinstance(answer, dict) or set(answer) != {"rows", "more"} or not isinstance(answer["more"], bool) \
            or not isinstance(answer["rows"], list):
        return None
    rows: list[CatalogueRow] = []
    for row in answer["rows"]:
        if not isinstance(row, list) or len(row) != width or not all(isinstance(value, str) for value in row):
            return None
        rows.append(tuple(row))
    if any(later <= earlier for earlier, later in zip(rows, rows[1:])):
        return None
    if rows and after is not None and rows[0] <= tuple(after):
        return None
    if answer["more"] and not rows:
        return None
    if kind == "synonyms" and any(reaches not in _REACHES or name not in set(names or ()) for name, reaches in rows):
        return None
    asked_calls = {(*call, *[""] * (3 - len(call))) for call in map(tuple, calls or ())}
    if kind == "qualified" and any(row[3] not in _QUALIFIED_REACHES or row[:3] not in asked_calls for row in rows):
        return None
    return rows, answer["more"]

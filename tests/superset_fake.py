"""A stand-in for Superset's MCP service: a real MCP server over streamable HTTP on loopback, served in a thread.

It offers the three tools mnemiq calls, each taking `request: dict` as Superset's do, and answers each call from a
handler the test sets; the extension's `table_rules`, which the adapter asks for the tables a statement reads,
answers no row rule where the test sets none, and its `tables_read`, which the adapter asks of every statement it
sends, the tables mnemiq reads (`tables_read_as_mnemiq`). What a handler returns reaches the client the way Superset
sends it: a dict as structured content beside its JSON text, an exception as an error result whose text is `Error: `
and then the exception's message.
That is the shape Superset's outermost middleware, `ToolResultCompatibilityMiddleware` in
`superset/mcp_service/middleware.py`, gives every error that reaches it, a refusal from `GlobalErrorHandlerMiddleware`
included. `bare_errors=True` sends the message alone.

Like Superset with authentication on, the transport answers 401 before any tool runs when a request carries no bearer,
or one the test refuses. Runs on mcp 1.x and 2.x.

`RecordingClient` stands in for the client instead, without a wire, where a test needs only what mnemiq sends and what
it makes of the answer.

Both send a successful `execute_sql` answer as Superset 7.0.0rc2 builds one (`as_rc2_answers`): with its account of the
one statement it ran, the count of rows and, for a result with no row, the statement's columns, where the handler gave
none of them. `as_rc2=False` sends each answer as the handler gives it, for a test of an answer rc2 would not send.
"""

from __future__ import annotations

import contextvars
import inspect
import json
import re
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anyio
import sqlglot
import uvicorn
from sqlglot import exp

from mnemiq.superset.extension import EXTENSION_TOOLS, TOOL_PREFIX

# Superset's own tools mnemiq calls, and every tool of the extension (the names come from `mnemiq.superset.extension`,
# their one source).
SUPERSET_TOOLS = ("execute_sql", "list_datasets", "get_database_info", "list_metrics", "get_dataset_info",
                  "get_chart_info", "get_chart_data", "query_dataset", "list_charts", "list_dashboards",
                  "generate_chart", "create_dataset", "create_virtual_dataset", "delete_chart",
                  "remove_chart_from_dashboard")
TOOLS = SUPERSET_TOOLS + tuple(TOOL_PREFIX + base for base in EXTENSION_TOOLS)

# A handler answers one tool call: given the call's `request` and the Authorization header it arrived with, it returns
# the payload, or an exception whose message becomes the error result's text.
Handler = Callable[[dict, "str | None"], Any]

# The Authorization header of the HTTP request a tool call arrived on, set by `_Transport` for that request.
_authorization: contextvars.ContextVar[str | None] = contextvars.ContextVar("authorization", default=None)


@dataclass(frozen=True)
class Call:
    tool: str
    request: dict
    authorization: str | None


@dataclass(frozen=True)
class Sent:
    tool: str
    request: dict
    timeout_s: float | None


class RecordingClient:
    """Stands in for `SupersetMcp`: records each call, and answers it with `answer`, a payload to return or an
    exception to raise, or a function of the call's request that returns or raises one; an `execute_sql` answer as
    rc2 builds it (`as_rc2_answers`) unless `as_rc2` is False."""

    def __init__(self, answer: dict | Exception | Callable[[dict], dict], *, as_rc2: bool = True) -> None:
        self.answer = answer
        self.as_rc2 = as_rc2
        self.calls: list[Sent] = []

    def call(self, tool: str, request: dict, *, timeout_s: float | None = None) -> dict:
        self.calls.append(Sent(tool, request, timeout_s))
        answer = self.answer(request) if callable(self.answer) else self.answer
        if isinstance(answer, Exception):
            raise answer
        return as_rc2_answers(request, answer) if tool == "execute_sql" and self.as_rc2 else answer


def as_rc2_answers(request: dict, payload):
    """`payload`, a handler's answer to `execute_sql`'s `request`, as Superset 7.0.0rc2 sends a successful one
    (`_convert_to_response` in `superset/mcp_service/sql_lab/tool/execute_sql.py`), where the handler left these out:
    its account of the one statement it ran (`statements[].executed_sql`), here the statement as sent, with its count of
    rows; the count of rows delivered (`row_count`); and, for a result with no row and no columns, the statement's own
    columns, as a DataFrame of no row names them. A dry run the handler answers as a success with no account of the
    statement (none, or an empty one) is answered as rc2 answers the dry run of a statement it would run as sent
    (`dry_run_as_sent`): no rows, and that account, which rc2 gives for every dry run it accepts. An error, an answer cut
    to size, an answer with no result set, and an answer giving any of these keep what they give."""
    if (request.get("dry_run") and isinstance(payload, dict) and payload.get("success") is True
            and not payload.get("statements") and isinstance(request.get("sql"), str)):
        return dry_run_as_sent(request)
    if (not isinstance(payload, dict) or payload.get("success") is not True or request.get("dry_run")
            or payload.get("_response_truncated") or not isinstance(payload.get("rows"), list)
            or not isinstance(request.get("sql"), str)):
        return payload
    answer, rows, sql = dict(payload), payload["rows"], request["sql"]
    if not rows and not answer.get("columns"):
        try:
            names = sqlglot.parse_one(sql, read="postgres").named_selects
        except sqlglot.errors.SqlglotError:
            names = []
        answer["columns"] = [{"name": name, "type": "object"} for name in names]
    answer.setdefault("row_count", len(rows))
    answer.setdefault("statements", [{"original_sql": sql, "executed_sql": sql, "row_count": len(rows),
                                      "data": None}])
    return answer


def dry_run_as_sent(request: dict) -> dict:
    """What Superset 7.0.0rc2's `execute_sql` answers a dry run (`dry_run: true`) of a statement it would run as it was
    sent: no rows, and the statement itself as its `executed_sql`, with the request's `limit`, when it carries one, in
    place of the statement's own, as rc2's `set_limit_value` puts it, in Superset mode's dialect."""
    from mnemiq.superset.settings import superset_dialect

    executed = request["sql"]
    if request.get("limit") is not None:
        dialect = superset_dialect()
        tree = sqlglot.parse_one(executed, read=dialect)
        tree.set("limit", exp.Limit(expression=exp.Literal.number(request["limit"])))
        executed = tree.sql(dialect=dialect)
    return {"success": True, "rows": None, "columns": None, "row_count": None, "affected_rows": None, "error": None,
            "error_type": None, "statements": [{"original_sql": request["sql"], "executed_sql": executed,
                                                "row_count": 0, "data": None}]}


def no_table_rule(request: dict) -> dict:
    """What the extension's `table_rules` answers where no row rule applies to the caller on any table asked; and an
    empty request, its probe (`extension.require_table_rules`), refused as the extension refuses one."""
    if "tables" not in request:
        return {"refused": "the request names no tables"}
    return {"tables": [{"table": name, "applies": False} for name in request["tables"]]}


def no_rules(answer: dict | Exception | Callable[[dict], dict]) -> Callable[[dict], dict]:
    """`RecordingClient`'s `answer`, with the extension's `table_rules`, which the adapter asks for the tables a statement
    reads on either dialect (told from `execute_sql` by its request, which carries no statement), answered with no row rule
    (`no_table_rule`), and its `tables_read`, which the adapter asks of every statement it sends (told by its request,
    which carries a statement and no time limit), as Superset reading the tables mnemiq reads (`tables_read_as_mnemiq`).
    Each dry run reaches `answer`, as rc2 answers one (`as_rc2_answers`)."""
    def answering(request: dict):
        if "sql" not in request and ("tables" in request or request == {}):
            return no_table_rule(request)
        if "sql" in request and "timeout" not in request:
            return tables_read_as_mnemiq(request)
        return answer(request) if callable(answer) else answer
    return answering


def without_rules(calls: list) -> list:
    """`calls`, a client's or the fake's recorded calls, without the extension's `table_rules` the adapter asks for the
    tables a statement reads, and its `tables_read`, which it asks of every statement it sends: the calls a test about
    something else reads."""
    return [call for call in calls if call.tool not in (TOOL_PREFIX + "table_rules", TOOL_PREFIX + "tables_read")]


def statements_run(calls: list) -> list:
    """`calls`, a client's or the fake's recorded calls, that ran a statement: `execute_sql`, not a dry run."""
    return [call for call in calls if call.tool == "execute_sql" and not call.request.get("dry_run")]


def ruled_as_rc2(sql: str) -> str:
    """`sql` as Superset 7.0.0rc2's `apply_rls` renders it with a placeholder rule (`1 = 1`) on every table mnemiq reads
    in it (`base_tables`, read in Superset mode's dialect), the rest as sent, as `dry_run_as_sent` answers a statement:
    each such table, at each place, in a subquery aliased by its alias, else by its name quoted as written
    (`RLSAsSubqueryTransformer`). What `tables_read` answers as `ruled` where Superset reads each of them wherever it
    stands. (rc2's own rendering of a whole statement is held to mnemiq's reading in `tests/test_superset_executed.py`,
    from rc2's own code.)"""
    from mnemiq.sql.scope import base_tables
    from mnemiq.superset.settings import superset_dialect

    dialect = superset_dialect()
    tree = sqlglot.parse_one(sql, read=dialect)
    spans = []
    for table in base_tables(tree, dialect):
        parts = [table.args[part] for part in ("catalog", "db", "this") if isinstance(table.args.get(part), exp.Identifier)]
        alias = table.args.get("alias")
        named = alias.this if isinstance(alias, exp.TableAlias) and isinstance(alias.this, exp.Identifier) else None
        start = min(part.meta["start"] for part in parts)
        end = (named or parts[-1]).meta["end"] + 1
        if named is not None:
            inner = re.sub(r"\s+AS\s*$", "", sql[start:named.meta["start"]], flags=re.IGNORECASE).rstrip()
            outer = sql[named.meta["start"]:end]
        else:
            inner = sql[start:end]
            outer = exp.to_identifier(table.name, quoted=True).sql(dialect=dialect)
        spans.append((start, end, f"(SELECT * FROM {inner} WHERE 1 = 1) {outer}"))
    for start, end, text in sorted(spans, reverse=True):
        sql = sql[:start] + text + sql[end:]
    return sql


def tables_read_as_mnemiq(request: dict) -> dict:
    """What the extension's `tables_read` answers where Superset's access check reads in a statement the tables mnemiq
    reads in it (`executed.physical_reads`, read in Superset mode's dialect), each in the request's schema where the
    statement names none, with no catalog, and renders it with every one of them wrapped (`ruled_as_rc2`); an answer
    over the tool's size bound (`TABLES_READ_ANSWER_BYTES`, measured as the tool measures it) answered
    `{"too_large": true}`, as the tool answers one; and an empty request, its probe, refused."""
    from mnemiq.superset.executed import physical_reads
    from mnemiq.superset.extension import TABLES_READ_ANSWER_BYTES
    from mnemiq.superset.settings import superset_dialect

    if "sql" not in request:
        return {"refused": "request", "field": "sql"}
    read = physical_reads(request["sql"], dialect=superset_dialect())
    answer = {"tables": [{"catalog": catalog or None, "schema": schema or request["schema"], "table": name}
                         for catalog, schema, name in read.values()],
              "ruled": ruled_as_rc2(request["sql"])}
    return {"too_large": True} if len(json.dumps(answer).encode()) > TABLES_READ_ANSWER_BYTES else answer


def empty_catalogue(request: dict, *more) -> dict:
    """What the extension's `catalogue_read` answers of a schema that defines no function, has no synonym reaching one
    or a database link, and no virtual column: no rows, whatever the kind; and an empty request, its probe, refused.
    The catalogue an Oracle adapter reads before it decides a statement (`mnemiq.superset.oracle_catalogue`)."""
    if "kind" not in request:
        return {"refused": "request", "field": "database_id"}
    return {"rows": [], "more": False}


def answering_dry_runs(handler: Callable) -> Callable:
    """`handler`, an `execute_sql` answer (a function of the request, and for `FakeSuperset` of its authorization too),
    with every dry run answered as Superset answers one of a statement it would run as sent (`dry_run_as_sent`): the
    dry run an adapter makes before each statement it sends."""
    def answer(request: dict, *more):
        return dry_run_as_sent(request) if request.get("dry_run") else handler(request, *more)
    return answer


def as_superset_runs(answer: dict | Exception | Callable[[dict], dict], *,
                     dry_runs: bool = False) -> Callable[[dict], dict]:
    """`RecordingClient`'s `answer` for every statement run, with the calls an adapter makes before each statement
    answered as Superset and the extension answer them: a dry run as sent (`dry_run_as_sent`), `tables_read` with the
    tables mnemiq reads (`tables_read_as_mnemiq`; told from `execute_sql` by its request, which carries no time limit),
    and `table_rules` with no row rule (`no_table_rule`); and the catalogue an Oracle adapter reads before it decides
    one, `catalogue_read` (told by its `kind`), empty (`empty_catalogue`). With `dry_runs`, `answer` answers each dry
    run too, as rc2 answers one (`as_rc2_answers`): a test of the dry run itself."""
    def answering(request: dict):
        if request.get("dry_run") and not dry_runs:
            return dry_run_as_sent(request)
        if "kind" in request:
            return empty_catalogue(request)
        if "sql" in request and "timeout" not in request:
            return tables_read_as_mnemiq(request)
        if "sql" not in request and ("tables" in request or request == {}):
            return no_table_rule(request)
        return answer(request) if callable(answer) else answer
    return answering


class FakeSuperset:
    """`with FakeSuperset() as fake:` serves at `fake.url` until the block ends.

    `structured_output=False` sends each answer as JSON text only, as Superset does when its structured output is
    off. `bare_errors=True` sends an error result's text without the `Error: ` Superset puts before it.
    `extension=False` is a Superset without the extension: every `extensions.*` call answers as rc2 does for a tool it
    does not have, with the text its `GlobalErrorHandlerMiddleware` (`superset/mcp_service/middleware.py`) puts in the
    place of the not-found error, which names the tool and an error id and says nothing of a missing tool.
    `as_rc2=False` sends each `execute_sql` answer as its handler gives it (`as_rc2_answers`)."""

    def __init__(self, *, structured_output: bool = True, bare_errors: bool = False, extension: bool = True,
                 as_rc2: bool = True) -> None:
        self.calls: list[Call] = []
        self._as_rc2 = as_rc2
        self.url: str | None = None
        self._structured = structured_output
        self._bare_errors = bare_errors
        self._extension = extension
        self._handlers: dict[str, Handler] = {}
        self._refused: set[str] = set()
        self._http_failure: tuple[int, str] | None = None
        self._close_streams = False
        self._cut_streams = False
        self._held: dict[str, float] = {}
        self._redirect_tool_call = False
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def reply(self, tool: str, fn: Handler) -> None:
        """Answer every later call of `tool` with `fn(request, authorization)`."""
        if tool not in TOOLS:
            raise ValueError(f"the fake serves only {TOOLS}")
        self._handlers[tool] = fn

    def error_text(self, message: str) -> str:
        """The text of the error result this fake sends for an exception whose message is `message`."""
        return message if self._bare_errors else f"Error: {message}"

    def refuse_token(self, value: str) -> None:
        """Answer 401 at the transport for a request carrying this bearer, before any tool runs."""
        self._refused.add(value)

    def fail_http(self, status: int, *, content_type: str = "application/json") -> None:
        """Answer every later request with this HTTP status at the transport, before any tool runs: a small JSON
        object, or with `content_type="text/html"` a sign-in page, as a proxy in front of Superset might send."""
        self._http_failure = (status, content_type)

    def close_stream_before_result(self, *, cut: bool = False, tool: str | None = None) -> None:
        """Answer every later tool call (with `tool`, every later call of that tool) with an event stream that ends
        before it carries the call's result. With `cut=True` the connection closes partway through the stream instead,
        so the client's read of it fails."""
        self._close_streams = tool or True
        self._cut_streams = cut

    def redirect_next_tool_call(self) -> None:
        """Answer the next `tools/call` POST with a same-origin 307 to the same path, as a proxy or a moved endpoint
        does: the client sends the call again there, its body as a stream."""
        self._redirect_tool_call = True

    def hold(self, method: str, seconds: float) -> None:
        """Hold every later request of this JSON-RPC method (`tools/call`, `tools/list`) for `seconds` before the
        server sees it, so no response to it starts until then: a server slow to take a request at all."""
        self._held[method] = seconds

    async def _answer(self, tool: str, request: dict):
        from mcp.types import CallToolResult, TextContent

        authorization = _authorization.get()
        self.calls.append(Call(tool, request, authorization))
        handler = self._handlers.get(tool)
        if not self._extension and tool.startswith("extensions."):
            outcome: Any = RuntimeError(f"Internal error in {tool}: An unexpected error occurred. Error ID: 3f9c0a1b. "
                                        "Please contact support if this persists.")
        elif handler is None and tool == TOOL_PREFIX + "table_rules":
            # The extension's `table_rules`, which the adapter asks for the tables a statement reads: no row rule,
            # unless a test replies otherwise.
            outcome = no_table_rule(request)
        elif handler is None and tool == TOOL_PREFIX + "tables_read":
            # The extension's `tables_read`, which the adapter asks of every statement it sends: the tables mnemiq
            # reads, unless a test replies otherwise.
            outcome = tables_read_as_mnemiq(request)
        elif handler is None:
            outcome = RuntimeError(f"the fake has no reply for {tool}")
        else:
            # In a worker thread, so a slow handler holds up only its own call.
            outcome = await anyio.to_thread.run_sync(handler, request, authorization)
        if isinstance(outcome, Exception):
            return CallToolResult(content=[TextContent(type="text", text=self.error_text(str(outcome)))], isError=True)
        if tool == "execute_sql" and self._as_rc2:
            outcome = as_rc2_answers(request, outcome)
        structured = outcome if self._structured and isinstance(outcome, dict) else None
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(outcome))],
                              structuredContent=structured)

    def _app(self):
        from mnemiq.mcp.server import _mcp_classes

        server_class, _ = _mcp_classes()
        # mcp 2.x moved statelessness from the server's constructor to `streamable_http_app()`, as `mcp_http_app` in
        # `mnemiq/mcp/server.py` handles for mnemiq's own door.
        moved = "stateless_http" in inspect.signature(server_class.streamable_http_app).parameters
        server = server_class("superset-fake") if moved else server_class("superset-fake", stateless_http=True)
        for name in TOOLS:
            server.tool(name=name, structured_output=False)(self._tool(name))
        app = server.streamable_http_app(stateless_http=True) if moved else server.streamable_http_app()
        return _Transport(app, self)

    def _tool(self, name: str):
        async def tool(request: dict):
            return await self._answer(name, request)

        tool.__name__ = name
        return tool

    def __enter__(self) -> FakeSuperset:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        self._server = uvicorn.Server(uvicorn.Config(self._app(), log_level="warning", lifespan="on"))
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [sock]}, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("the fake Superset did not start")
            time.sleep(0.02)
        self.url = f"http://127.0.0.1:{port}/mcp"
        return self

    def __exit__(self, *exc_info) -> None:
        self._server.should_exit = True
        self._thread.join(30)


class _Transport:
    """ASGI in front of the MCP app: refuses at the HTTP layer as Superset's transport does, and hands each request's
    Authorization header to the tool call it carries."""

    def __init__(self, app, fake: FakeSuperset) -> None:
        self.app, self.fake = app, fake

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        authorization = next((value.decode("latin-1") for name, value in scope.get("headers", [])
                              if name.lower() == b"authorization"), None)
        scheme, _, bearer = (authorization or "").partition(" ")
        if self.fake._http_failure is not None:
            status, content_type = self.fake._http_failure
            if content_type == "text/html":
                await _send(send, status, b"text/html; charset=utf-8", b"<html><body><h1>Sign in</h1></body></html>")
            else:
                await _respond(scope, receive, send, status, {"error": "the fake failed this request"})
            return
        if scheme.lower() != "bearer" or not bearer or bearer in self.fake._refused:
            await _respond(scope, receive, send, 401, {"error": "invalid_token",
                                                       "error_description": "Authentication required"},
                           headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})
            return
        if (self.fake._close_streams or self.fake._held or self.fake._redirect_tool_call) \
                and scope.get("method") == "POST":
            body, receive = await _buffered(receive)
            method = _jsonrpc_method(body)
            if self.fake._redirect_tool_call and method == "tools/call":
                self.fake._redirect_tool_call = False
                location = scope["path"].encode("latin-1") + b"?redirected=1"
                await send({"type": "http.response.start", "status": 307,
                            "headers": [(b"location", location), (b"content-length", b"0")]})
                await send({"type": "http.response.body", "body": b""})
                return
            if method in self.fake._held:
                await anyio.sleep(self.fake._held[method])
            if self.fake._close_streams and method == "tools/call" \
                    and self.fake._close_streams in (True, _jsonrpc_tool(body)):
                if self.fake._cut_streams:
                    await send({"type": "http.response.start", "status": 200,
                                "headers": [(b"content-type", b"text/event-stream")]})
                    await send({"type": "http.response.body", "body": b": cut\n\n", "more_body": True})
                    return  # uvicorn closes the connection of a response left unfinished
                await _send(send, 200, b"text/event-stream", b"")
                return
        token = _authorization.set(authorization)
        try:
            await self.app(scope, receive, send)
        finally:
            _authorization.reset(token)


async def _respond(scope, receive, send, status: int, body: dict, headers: dict | None = None) -> None:
    from starlette.responses import JSONResponse

    await JSONResponse(body, status_code=status, headers=headers)(scope, receive, send)


async def _send(send, status: int, content_type: bytes, body: bytes) -> None:
    """A complete response with this status, content type and body; an empty event stream ends at once."""
    await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", content_type)]})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _buffered(receive):
    """Read the whole request body, and return it with a `receive` that hands it on to the app unchanged."""
    chunks, more = [], True
    while more:
        message = await receive()
        chunks.append(message.get("body", b""))
        more = message.get("more_body", False)
    body, replayed = b"".join(chunks), False

    async def replay():
        nonlocal replayed
        if not replayed:
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return body, replay


def _jsonrpc_tool(body: bytes) -> str | None:
    """The tool a `tools/call` request names."""
    try:
        message = json.loads(body)
    except ValueError:
        return None
    params = message.get("params") if isinstance(message, dict) else None
    return params.get("name") if isinstance(params, dict) else None


def _jsonrpc_method(body: bytes) -> str | None:
    try:
        message = json.loads(body)
    except ValueError:
        return None
    return message.get("method") if isinstance(message, dict) else None

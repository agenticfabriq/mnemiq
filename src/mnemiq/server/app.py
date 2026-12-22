"""HTTP API over Runtime: the same seam mcp/server.py wraps, as JSON + SSE.

Deferrals are 200s with deferred=true -- refusal is an answer, not a transport error.
"""

from __future__ import annotations

import ipaddress
import logging
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mnemiq.agent.route import UnknownMode, offered_modes
from mnemiq.profiles import UnknownProfile
from mnemiq.contract import HistoryTurn, IdentityContext
from mnemiq.server.openai_compat import mount_openai
from mnemiq.server.serialize import answer_payload
from mnemiq.server.sse import chat_stream
from mnemiq.server.superset_build import mount_superset_build
from mnemiq.server.superset_conversations import mount_superset_conversations
from mnemiq.server.v1_refusals import NotPermitted, refused, unknown_profile

logger = logging.getLogger(__name__)

# Between two attempts to build a runtime that could not be built: each attempt reads the manifest and opens the store,
# and a request in between is refused without one.
_RETRY_AFTER_S = 5.0
# What a request is told while the runtime is not built: never the reason, which names the deployment's files and
# sources, and which /healthz, open to anyone, does not tell either. The server log has it.
_UNREADY = ("mnemiq is not ready to answer: its runtime could not be built, and the operator's server log says why. "
            "It is built again at a later request.")


def _now() -> float:
    return time.monotonic()


class RuntimeBuildFailed(RuntimeError):
    """A runtime build's failure repeated during the wait where the failure itself cannot be copied: its kind and
    words."""


def _copied(exc: BaseException) -> BaseException:
    """A copy of `exc` with no traceback, its cause copied the same way (the MCP server's message reads the cause): its
    kind, words and attributes, made without its constructor. One that cannot be made so, or would not say the same
    words (a `UnicodeDecodeError`'s details are not its arguments; a pydantic `ValidationError` is not made from its
    arguments), is a `RuntimeBuildFailed` carrying its kind and words."""
    kind = type(exc)
    try:
        copy = kind.__new__(kind, *exc.args)
        copy.args = exc.args
        copy.__dict__.update(getattr(exc, "__dict__", {}))
        same = str(copy) == str(exc)
    except Exception:
        same = False
    if not same:
        copy = RuntimeBuildFailed(f"{kind.__name__}: {exc}")
    if exc.__cause__ is not None:
        copy.__cause__ = _copied(exc.__cause__)
    copy.__suppress_context__ = exc.__suppress_context__
    return copy


def _readiness(runtime):
    """What a route calls once its caller and every scope it needs are judged: builds a deferred runtime, or refuses
    with 503 and `_UNREADY`. None for a runtime already built at startup, which needs nothing."""
    if not isinstance(runtime, DeferredRuntime):
        return None

    def ready() -> None:
        try:
            runtime.get()
        except Exception:  # logged where it was raised
            raise HTTPException(status_code=503, detail=_UNREADY) from None

    return ready


def built_first(runtime, dependency):
    """`dependency`, the door's judgement of the caller, then the runtime built if it is deferred: a caller the door
    refuses keeps that refusal and starts no build, a path no route serves stays a 404, and no answer or stream starts
    without a runtime. Bound to the route, not the path, so an app mounted under a prefix is held to it too."""
    if (built := _readiness(runtime)) is None:
        return dependency

    def ready(found=Depends(dependency)):
        built()
        return found

    return ready


class DeferredRuntime:
    """The runtime of an HTTP server whose startup could not build one (a refused manifest, no snapshot yet, a missing
    extension): built for a later request that needs it (`built_first`), at most once each `_RETRY_AFTER_S`, and kept
    once built. Until then `/healthz` says it is not ready. Its `settings` are the startup settings until it is built,
    which is what a route reads as it is mounted. A failure is kept as a copy without frames (`_copied`), so it holds
    nothing the build opened and no caller's frame."""

    def __init__(self, settings, build, on_built=None):
        self._startup_settings = settings
        self._build = build
        self._on_built = on_built
        self._runtime = None
        self._failure: Exception | None = None
        self._failed_at = 0.0
        self._lock = threading.Lock()

    @property
    def settings(self):
        return self._startup_settings if self._runtime is None else self._runtime.settings

    def built(self):
        """The runtime if it is built, else None: never builds it."""
        return self._runtime

    def get(self):
        """The runtime, built now if it is not yet and the last attempt is `_RETRY_AFTER_S` old; else that attempt's
        failure again."""
        with self._lock:
            if self._runtime is not None:
                return self._runtime
            kept = self._failure if self._failure is not None and _now() - self._failed_at < _RETRY_AFTER_S else None
            if kept is None:
                try:
                    runtime = self._build()
                except Exception as exc:
                    # Its words, not the failure: a handler that keeps records (a test's capture, a memory handler)
                    # would otherwise keep the failure and every frame it holds.
                    logger.warning("mnemiq's runtime could not be built (%s): %s", type(exc).__name__, str(exc))
                    # Kept as a copy with no frames, its cause copied too: the failure itself goes to this caller,
                    # every detail of it, and the frames it holds (the build's, this caller's) are kept by no one.
                    self._failure, self._failed_at = _copied(exc), _now()
                    raise
                self._runtime, self._failure = runtime, None
        if kept is not None:
            raise _copied(kept)  # each caller its own: the kept copy never travels, so it gathers no caller's frame
        if self._on_built is not None:
            self._on_built(runtime)
        return runtime

    def __getattr__(self, name):
        return getattr(self.get(), name)

# The built workbench lands inside the package so a wheel picks it up with no manifest
# entry. It is gitignored: the repo carries the source, the build carries the bundle.
STATIC_DIR = Path(__file__).parent / "static"

_UNBUILT = """<!doctype html><meta charset="utf-8"><title>mnemiq</title>
<body style="font:14px ui-monospace,monospace;padding:3rem;max-width:34rem">
<h1 style="font-size:1rem">The workbench is not built yet.</h1>
<p>Build it, then reload this page:</p>
<pre>cd workbench &amp;&amp; pnpm install &amp;&amp; pnpm build</pre>
<p>The API is already serving: <code>/v1/ask</code>, <code>/v1/chat</code>,
<code>/v1/schema</code>.</p>
"""


class AskBody(BaseModel):
    question: str
    mode: str | None = None
    profile: str | None = None  # None: the deployment's default
    # Prior turns the caller wants this question read against. Untrusted: the engine
    # replays only those whose grant_fingerprint matches the CURRENT identity's
    # boundary, so echoing another identity's turn buys nothing (agent/history.py).
    # A turn that does not say which metrics it depends on (a workbench from before the field) is read as unknown and
    # not replayed (`vouched_history`).
    history: list[HistoryTurn] | None = None


class _Workbench(StaticFiles):
    """Serves the built bundle with the two cache lifetimes it actually has.

    Vite content-hashes everything under `assets/`, so those URLs are immutable and
    may be kept forever. `index.html` is the one file whose name never changes, and
    it is what names the current hashes -- cached, it pins the browser to whatever
    bundle it was built against, and a rebuild silently changes nothing. It must be
    revalidated on every load; `no-cache` means "ask first", not "do not store", so
    an unchanged build still answers 304.
    """

    def file_response(self, full_path, stat_result, scope, status_code=200):
        response = super().file_response(full_path, stat_result, scope, status_code)
        immutable = "/assets/" in scope.get("path", "")
        response.headers["cache-control"] = (
            "public, max-age=31536000, immutable" if immutable else "no-cache"
        )
        return response


def caller_dependency(doors, door: str = "v1", *, delegated: bool = False):
    """The FastAPI dependency that turns a request into its verified caller at `door` ("v1" or "openai"), or into
    the door's refusal: 401 with `WWW-Authenticate: Bearer`, 403 for another tenant or a token without the
    `db.read` scope (with RFC 6750's insufficient-scope challenge), 503 for an unreadable map. On /v1 a 403's body
    also carries `end_session_url`, the doors' own, null when unset.

    `delegated` (on /v1, for Superset mode) gives the caller as a `Delegation`: verified the same way, with the Bearer
    that verification read, to be handed on to Superset unchanged.

    Every value of every header goes to the door, keyed by lowercase name, so a credential sent twice is seen as
    sent twice. A plain function, so FastAPI runs it in a worker thread: a key fetch may block."""
    from mnemiq.auth.doors import DoorRefusal

    judge = doors.v1_delegation if delegated and door == "v1" else getattr(doors, door)

    def caller(request: Request):
        headers: dict[str, list[str]] = {}
        for name, value in request.headers.items():
            headers.setdefault(name.lower(), []).append(value)
        try:
            return judge(headers)
        except DoorRefusal as exc:
            challenge = exc.challenge or ("Bearer" if exc.status == 401 else None)
            headers = {"WWW-Authenticate": challenge} if challenge else None
            if exc.status == 403 and door == "v1":
                raise NotPermitted(exc.reason, headers, doors.end_session_url) from None
            raise HTTPException(status_code=exc.status, detail=exc.reason, headers=headers) from None

    return caller


@dataclass(frozen=True)
class _Asker:
    """Who a /v1 request asks as, and what the runtime is handed beside them: in Superset mode the token the door
    verified, as `delegation`, which every call the request makes to Superset carries; nothing in direct mode.
    `scopes` are that token's verified scopes, which the build routes read (`server/superset_build.py`); none in direct
    mode."""

    identity: IdentityContext
    handed: dict
    scopes: frozenset[str] = frozenset()
    # Called by a Superset route once it has judged the scopes it needs beyond this caller's (`superset_build._builder`):
    # builds a deferred runtime there, so a caller the route refuses gets its refusal and starts no build.
    ready: Callable[[], None] | None = None


def build_app(
    runtime, identity, heartbeat_s: float = 15.0, static_dir: Path | None = None, *, doors=None, mcp_app=None
) -> FastAPI:
    """`identity` serves every caller when `doors` is None (no issuer configured). With doors, every /v1 route
    takes the caller its token names, needs the `db.read` scope as MCP's read tools do, and `identity` is never used.

    In Superset mode (`runtime.settings.superset_mode`) `/v1/ask`, `/v1/chat` and `/v1/schema` also hand the runtime
    the Bearer the door verified, as `delegation`, so Superset answers as the person it names, and each refusal from
    Superset reaches the person as `server/superset_refusals.py` says, never as a 500.

    No route here writes to the source database: `Runtime.write` is reached from MCP's `db_write` and the CLI alone,
    and a route that wrote there would need the `db.write` scope too. In Superset mode the build routes
    (`server/superset_build.py`) write Superset's own metadata, its dashboards, charts and datasets, never the source
    database: they need the token's `db.read` and Superset's write scopes (`superset:chart:write
    superset:dashboard:write superset:dataset:write`), and no mnemiq scope of their own."""
    lifespan = None
    if mcp_app is not None:
        @asynccontextmanager
        async def lifespan(_app):
            # The MCP app's session manager runs for the life of the server, stateless or not.
            async with mcp_app.router.lifespan_context(mcp_app):
                yield

    app = FastAPI(title="mnemiq", version="v1", lifespan=lifespan)

    @app.exception_handler(NotPermitted)
    async def not_permitted(request: Request, exc: NotPermitted) -> JSONResponse:
        return JSONResponse({"detail": exc.detail, "end_session_url": exc.end_session_url},
                            status_code=exc.status_code, headers=exc.headers)

    if doors is None:
        def caller() -> IdentityContext:
            return identity
    else:
        caller = caller_dependency(doors, "v1")

    superset = getattr(getattr(runtime, "settings", None), "superset_mode", False) is True
    if not superset:
        def asker(who: IdentityContext = Depends(caller)) -> _Asker:
            return _Asker(who, {})
    elif doors is None:
        # No issuer, which startup refuses in Superset mode: no token to hand on, so the runtime refuses each request.
        def asker() -> _Asker:
            return _Asker(identity, {"delegation": None})
    else:
        verified = caller_dependency(doors, "v1", delegated=True)

        def asker(found=Depends(verified)) -> _Asker:
            return _Asker(found.identity, {"delegation": found.token}, found.scopes, ready=_readiness(runtime))
    # The /v1 routes below ask through `asked`, which builds a deferred runtime once the caller is judged; the Superset
    # mounts through `asker`, whose `ready` each calls once it has judged its own scopes too.
    asked = built_first(runtime, asker)

    @app.get("/healthz")
    def healthz() -> dict:
        built = runtime.built() if isinstance(runtime, DeferredRuntime) else runtime
        if built is None:
            return {"ok": True, "ready": False}  # serving, without a runtime yet: never builds one
        # With a watcher, how long since it confirmed the published snapshot: a poll that hangs logs nothing, so this
        # is where its age shows.
        status = getattr(built, "control_status", None)
        control = status() if callable(status) else None
        return {"ok": True} if control is None else {"ok": True, "control": control}

    @app.get("/v1/whoami")
    def whoami(who: IdentityContext = Depends(caller)) -> dict:
        # What the workbench keys its stored threads by, so one browser never shows a user another's. `verified`
        # tells a token's identity from the one settings identity, whose threads the browser may keep.
        # `end_session_url` is where its Sign out ends, at the identity provider: operator configuration, never
        # anything the request carries, and told only to a caller the door has verified.
        return {"principal_id": who.principal_id, "tenant_id": who.tenant_id, "verified": doors is not None,
                "end_session_url": doors.end_session_url if doors is not None else None}

    @app.post("/v1/ask")
    def ask(body: AskBody, asking: _Asker = Depends(asked)) -> dict:
        try:
            return answer_payload(
                runtime.ask(body.question, asking.identity, mode=body.mode, history=body.history,
                            profile=body.profile, **asking.handed)
            )
        except UnknownProfile as exc:
            # Composed from what this caller may pick. Unknown and forbidden read alike, and neither repeats the name.
            raise unknown_profile(exc) from exc
        except UnknownMode as exc:
            # Built from the modes this runtime offers, not from `str(exc)`. The text this
            # particular exception carries happens to be safe -- the caller's own override and a
            # fixed list -- but "safe because this exception is safe" is the reasoning that puts an
            # error's words on the wire, and it stops holding the moment the message gains a field
            # or another exception reaches this handler. Same rule as the stream's error frame:
            # what the caller is told is composed here, from what this layer already knows.
            raise HTTPException(
                status_code=422,
                detail=f"unknown mode; this deployment offers: {offered_modes(getattr(runtime, 'router', None))}",
            ) from exc
        except Exception as exc:
            if (answer := refused(exc, doors)) is None:
                raise
            raise answer from None

    @app.post("/v1/chat")
    def chat(body: AskBody, asking: _Asker = Depends(asked)) -> StreamingResponse:
        # The caller is resolved before the stream starts, so a refusal is a plain 401, never an error frame.
        return StreamingResponse(
            chat_stream(runtime, asking.identity, body.question, body.mode,
                        heartbeat_s=heartbeat_s, history=body.history, profile=body.profile, **asking.handed),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    @app.get("/v1/schema")
    def schema(asking: _Asker = Depends(asked)) -> dict:
        # `scope` rather than `schema`: the opening screen's starters are access-scoped from the
        # same grant resolution as the cards, so the two cannot disagree (M32).
        try:
            return runtime.scope(asking.identity, **asking.handed)
        except Exception as exc:
            if (answer := refused(exc, doors)) is None:
                raise
            raise answer from None

    if mcp_app is not None:
        from starlette.routing import Route

        # Each of the MCP app's own paths, exactly: /mcp and its protected-resource metadata. Routed whole to that
        # app, which sees the path unchanged, so its door is /mcp and never /mcp/mcp.
        for path in [getattr(route, "path", None) for route in mcp_app.routes]:
            if path:
                app.router.routes.append(Route(path, endpoint=mcp_app))

    mount_openai(app, runtime, doors, heartbeat_s=heartbeat_s)
    if superset:
        build = mount_superset_build(app, runtime, doors, asker)
        mount_superset_conversations(app, runtime, doors, asker, build, heartbeat_s=heartbeat_s)

    # Mounted last, so it can only claim paths no API route above already answered.
    built = static_dir if static_dir is not None else STATIC_DIR
    if (built / "index.html").is_file():
        app.mount("/", _Workbench(directory=built, html=True), name="workbench")
    else:

        @app.get("/", response_class=HTMLResponse)
        def unbuilt() -> str:
            return _UNBUILT

    return app


def _run_uvicorn(app, host: str, port: int) -> None:  # seam for tests
    import uvicorn

    uvicorn.run(app, host=host, port=port)


def serve_http(settings, host: str, port: int) -> None:
    try:
        import uvicorn  # noqa: F401  -- fail before building a runtime
    except ImportError as exc:
        raise SystemExit(
            "the HTTP server needs the server extra: uv sync --extra server"
        ) from exc
    from mnemiq.auth.config import auth_config_from_settings
    from mnemiq.config import identity_from_settings
    from mnemiq.runtime import build_runtime
    from mnemiq.superset.settings import check_superset_settings

    # Before the runtime: a configuration the doors cannot enforce stops here, having opened nothing.
    cfg = auth_config_from_settings(settings) if settings is not None else None
    if settings is not None:
        # In direct mode as well: a Superset database id set without the URL is refused there, rather than served
        # directly with mnemiq's own credential.
        check_superset_settings(settings, cfg)
    from mnemiq.setup_failures import SETUP_FAILURES

    identity_map = None
    if cfg is not None and cfg.map_path:
        from mnemiq.auth.identity_map import IdentityMap, IdentityMapUnavailable

        try:
            identity_map = IdentityMap.read(cfg.map_path, issuers=cfg.issuers,
                                            groups_passthrough=bool(cfg.oidc and cfg.oidc.groups_claim),
                                            oidc_issuer=cfg.oidc.issuer if cfg.oidc else None)
        except IdentityMapUnavailable:
            pass  # logged where it was read; every request is refused until it is fixed
    # A long-running server watches the published snapshot from a thread of its own, so no request reads the control
    # database; the same process runs uvicorn below, with no forked workers. Built here when it can be; when the
    # deployment's setup is not ready (its manifest refused, no snapshot yet), the server starts without it and builds
    # it at a later request (`DeferredRuntime`), so an operator repairs the deployment with no restart. Any other
    # failure stops startup, as it always has.
    deferred = DeferredRuntime(
        settings, lambda: build_runtime(settings).start_watcher(),
        on_built=None if identity_map is None else (
            lambda built: identity_map.warn_undeclared_roles(getattr(built, "authz", None))))
    try:
        runtime = deferred.get()
    except SETUP_FAILURES:
        runtime = deferred
    doors = mcp_app = None
    if cfg is not None:
        from mnemiq.auth.doors import HttpDoors

        doors = HttpDoors(cfg)
        if cfg.mcp_http:
            from mnemiq.mcp.server import mcp_http_app

            # Unbuilt, the MCP server is handed the factory, as over stdio: it lists its tools and tells each call why.
            mcp_app = mcp_http_app(deferred.get if runtime is deferred else runtime, cfg)
    elif not _loopback(host):
        logger.warning("serving every caller on %s as the one identity in MNEMIQ_PRINCIPAL/MNEMIQ_ROLES; set "
                       "MNEMIQ_OIDC_ISSUER to take each request's identity from its own token", host)
    _run_uvicorn(build_app(runtime, identity_from_settings(settings), doors=doors, mcp_app=mcp_app),
                 host=host, port=port)


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False

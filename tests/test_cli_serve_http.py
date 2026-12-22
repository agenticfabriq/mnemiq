import pytest

from mnemiq.cli import build_parser


def test_serve_parses_http_flags():
    args = build_parser().parse_args(["serve", "--http", "--host", "0.0.0.0", "--port", "9000"])
    assert args.http is True and args.host == "0.0.0.0" and args.port == 9000


def test_serve_defaults_to_stdio_mcp():
    args = build_parser().parse_args(["serve"])
    assert args.http is False


def test_serve_http_builds_runtime_then_runs_uvicorn(monkeypatch):
    import mnemiq.server.app as server_app

    class _Built:  # a runtime: serve_http starts its watcher and serves what that returns
        def start_watcher(self):
            return self

    calls, rt = {}, _Built()
    monkeypatch.setattr("mnemiq.runtime.build_runtime", lambda s: rt)
    monkeypatch.setattr(server_app, "build_app", lambda rt, ident, **kw: ("APP", rt))
    monkeypatch.setattr(server_app, "_run_uvicorn",
                        lambda app, host, port: calls.update(app=app, host=host, port=port))
    server_app.serve_http(settings=None, host="127.0.0.1", port=8080)
    assert calls["app"][1] is rt and calls["port"] == 8080


class _Runtime:
    """A built runtime, as far as the routes below read one, counting the watchers started."""

    def __init__(self):
        self.watchers = 0

    def start_watcher(self):
        self.watchers += 1
        return self

    def control_status(self):
        return None

    def scope(self, identity, **handed):
        return {"tables": []}


def _serving(monkeypatch, outcomes, settings=None):
    """`serve_http` with `build_runtime` answering each attempt from `outcomes` (an exception is raised), and the app
    it would run, with the attempts made."""
    from fastapi.testclient import TestClient

    import mnemiq.server.app as server_app
    from mnemiq.config import Settings

    attempts, served = [], {}

    def build(settings):
        outcome = outcomes[len(attempts)]
        attempts.append(outcome)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr("mnemiq.runtime.build_runtime", build)
    monkeypatch.setattr(server_app, "_run_uvicorn", lambda app, host, port: served.update(app=app))
    server_app.serve_http(settings or Settings(), host="127.0.0.1", port=0)
    return TestClient(served["app"]), attempts


def test_serve_http_starts_without_its_runtime_and_builds_it_at_a_later_request(monkeypatch):
    """A deployment whose manifest is refused at startup still serves: /healthz says it is not ready, a request that
    needs the runtime is told so in a fixed sentence (the server log has the reason), and once the manifest is
    repaired the next request builds the runtime, starts its watcher once, and is answered."""
    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 0)
    refused, built = ManifestError("/srv/layout/sources.json: catalog 'P' is given twice"), _Runtime()
    client, attempts = _serving(monkeypatch, [refused, refused, built])
    assert len(attempts) == 1
    assert client.get("/healthz").json() == {"ok": True, "ready": False}
    assert client.get("/v1/whoami").status_code == 200 and len(attempts) == 1  # needs no runtime
    unready = client.get("/v1/schema")
    assert unready.status_code == 503 and unready.json() == {"detail": server_app._UNREADY}
    assert client.get("/v1/schema").json() == {"tables": []} and len(attempts) == 3
    assert client.get("/healthz").json() == {"ok": True} and built.watchers == 1
    client.get("/v1/schema")
    assert len(attempts) == 3 and built.watchers == 1  # built once, kept


def test_serve_http_waits_five_seconds_between_attempts_to_build_its_runtime(monkeypatch):
    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError

    now = [100.0]
    monkeypatch.setattr(server_app, "_now", lambda: now[0])
    client, attempts = _serving(monkeypatch, [ManifestError("refused"), ManifestError("refused"), _Runtime()])
    now[0] = 104.9
    assert client.get("/v1/schema").status_code == 503 and len(attempts) == 1
    now[0] = 105.1
    assert client.get("/v1/schema").status_code == 503 and len(attempts) == 2


def test_serve_http_still_stops_at_startup_on_a_failure_that_is_not_the_deployments_setup(monkeypatch):
    with pytest.raises(OSError):
        _serving(monkeypatch, [OSError("disk full")])


def _deferred(outcomes):
    from mnemiq.server.app import DeferredRuntime

    built = []

    def build():
        outcome = outcomes[len(built)]
        built.append(outcome)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return DeferredRuntime(None, build), built


def test_a_deferred_runtime_is_built_only_for_a_verified_caller_of_a_route_that_reads_it(monkeypatch):
    """The caller is judged first: an anonymous request keeps its challenge, a path no route serves and a door that is
    not served answer 404, and none of them starts a build."""
    from fastapi.testclient import TestClient

    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError
    from tests.test_server_identity import _RT, SETTINGS_IDENTITY, _auth, _doors

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 0)
    deferred, built = _deferred([ManifestError("refused"), _RT()])
    client = TestClient(server_app.build_app(deferred, SETTINGS_IDENTITY, doors=_doors()))
    anonymous = client.get("/v1/schema")
    assert anonymous.status_code == 401 and anonymous.headers["www-authenticate"] == "Bearer" and built == []
    assert client.get("/v1/nothing-here", headers=_auth()).status_code == 404 and built == []
    assert client.get("/openai/v1/models", headers=_auth()).status_code == 404 and built == []
    unready = client.get("/v1/schema", headers=_auth())
    assert unready.status_code == 503 and unready.json() == {"detail": server_app._UNREADY} and len(built) == 1
    assert client.get("/v1/schema", headers=_auth()).status_code == 200 and len(built) == 2


def test_a_deferred_runtime_is_built_before_a_stream_starts_on_an_app_mounted_under_a_prefix(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError
    from tests.test_server_identity import SETTINGS_IDENTITY

    deferred, built = _deferred([ManifestError("refused")])
    parent = FastAPI()
    parent.mount("/mnemiq", server_app.build_app(deferred, SETTINGS_IDENTITY))
    unready = TestClient(parent).post("/mnemiq/v1/chat", json={"question": "q"})
    assert unready.status_code == 503 and unready.json() == {"detail": server_app._UNREADY} and len(built) == 1


def test_serve_http_holds_no_lock_on_a_store_whose_snapshot_is_missing(tmp_path, monkeypatch):
    """The operator repairs a deployment with no snapshot by running `mnemiq enrich` and `mnemiq build` beside the
    server, each of which opens the store for writing: the failed build at startup leaves it unlocked."""
    import subprocess
    import sys

    import mnemiq.server.app as server_app
    from mnemiq.config import Settings

    store = tmp_path / "store.duckdb"
    served = {}
    monkeypatch.setattr(server_app, "_run_uvicorn", lambda app, host, port: served.update(app=app))
    server_app.serve_http(Settings(store_path=str(store)), host="127.0.0.1", port=0)
    assert store.exists() and "app" in served
    opened = subprocess.run([sys.executable, "-c", "import duckdb, sys; duckdb.connect(sys.argv[1]).close()",
                             str(store)], capture_output=True, text=True)
    assert opened.returncode == 0, opened.stderr


def test_serve_http_under_local_only_starts_when_an_extension_is_not_ready(tmp_path, monkeypatch):
    """The extensions are checked as the runtime is built, from the reading it is built with, as a typed setup failure
    the server starts through; the startup check keeps its endpoint checks."""
    from fastapi.testclient import TestClient

    import mnemiq.cli as cli
    import mnemiq.duckdb_extensions as extensions
    import mnemiq.server.app as server_app
    from mnemiq.config import Settings
    from mnemiq.duckdb_extensions import ExtensionsNotReady

    checked = []

    def check(names):
        checked.append(sorted(names))
        raise ExtensionsNotReady("not ready")

    monkeypatch.setattr(extensions, "check_extensions", check)
    monkeypatch.setattr(Settings, "_local_only_walk", lambda self: ([], []))
    monkeypatch.setenv("MNEMIQ_LOCAL_ONLY", "1")
    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    manifest = tmp_path / "sources.json"
    manifest.write_text('[{"id": "a", "kind": "sqlite", "target": "x", "catalog": null, "schema": "main"}]')
    monkeypatch.setenv("MNEMIQ_SOURCES_PATH", str(manifest))
    served = {}
    monkeypatch.setattr(server_app, "_run_uvicorn", lambda app, host, port: served.update(app=app))
    assert cli.main(["serve", "--http"]) == 0
    assert checked == [sorted([*extensions.STORE_EXTENSIONS, "sqlite"])]
    assert TestClient(served["app"]).get("/healthz").json() == {"ok": True, "ready": False}


def test_the_openai_door_judges_its_caller_before_a_deferred_runtime_is_built(tmp_path, monkeypatch):
    """Its refusal stays in OpenAI's shape and starts no build; a verified caller is told the runtime is not ready, as a
    503, never the 500 a failed read would be."""
    from fastapi.testclient import TestClient

    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError
    from tests.test_openai_compat import _RT, SETTINGS_IDENTITY, _as, _doors, _static

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 0)
    deferred, built = _deferred([ManifestError("refused"), _RT()])
    client = TestClient(server_app.build_app(deferred, SETTINGS_IDENTITY, static_dir=_static(tmp_path),
                                             doors=_doors(tmp_path)))
    assert client.get("/openai/v1/models").status_code == 401 and built == []
    unready = client.get("/openai/v1/models", headers=_as())
    assert unready.status_code == 503 and len(built) == 1
    assert client.get("/openai/v1/models", headers=_as()).status_code == 200 and len(built) == 2


def test_an_openai_route_mounted_under_a_prefix_answers_a_deferred_runtime_in_openais_shape(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError
    from tests.test_openai_compat import SETTINGS_IDENTITY, _as, _doors, _static

    deferred, built = _deferred([ManifestError("refused")])
    parent = FastAPI()
    parent.mount("/service", server_app.build_app(deferred, SETTINGS_IDENTITY, static_dir=_static(tmp_path),
                                                   doors=_doors(tmp_path)))
    unready = TestClient(parent).get("/service/openai/v1/models", headers=_as())
    assert unready.status_code == 503 and unready.json()["error"]["message"] == server_app._UNREADY, unready.text
    assert len(built) == 1


@pytest.mark.parametrize("root", ["/", "/open"])
def test_an_openai_route_behind_a_proxy_that_stripped_its_prefix_answers_in_openais_shape(tmp_path, root):
    """A root path the request's path does not continue with a slash (a proxy that already stripped it, or `/`) is not
    stripped by Starlette's routing, so not by the error shape's reading either."""
    from fastapi.testclient import TestClient

    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError
    from tests.test_openai_compat import SETTINGS_IDENTITY, _as, _doors, _static

    deferred, built = _deferred([ManifestError("refused")])
    app = server_app.build_app(deferred, SETTINGS_IDENTITY, static_dir=_static(tmp_path), doors=_doors(tmp_path))
    unready = TestClient(app, root_path=root).get("/openai/v1/models", headers=_as())
    assert unready.status_code == 503 and unready.json()["error"]["message"] == server_app._UNREADY, unready.text
    assert len(built) == 1

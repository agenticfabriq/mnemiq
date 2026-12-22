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
    """A built runtime, as far as the routes below read one."""

    def start_watcher(self):
        return self

    def control_status(self):
        return None

    def scope(self, identity, **handed):
        return {"tables": []}


def _serving(monkeypatch, outcomes):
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
    server_app.serve_http(Settings(), host="127.0.0.1", port=0)
    return TestClient(served["app"]), attempts


def test_serve_http_starts_without_its_runtime_and_builds_it_at_a_later_request(monkeypatch):
    """A deployment whose manifest is refused at startup still serves: /healthz says it is not ready, a request that
    needs the runtime is told so without the reason (the server log has it), and once the manifest is repaired the
    next request builds the runtime and is answered."""
    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 0)
    refused = ManifestError("/srv/layout/sources.json: catalog 'P' is given twice")
    client, attempts = _serving(monkeypatch, [refused, refused, _Runtime()])
    assert len(attempts) == 1
    assert client.get("/healthz").json() == {"ok": True, "ready": False}
    assert client.get("/v1/whoami").status_code == 200 and len(attempts) == 1  # needs no runtime
    unready = client.get("/v1/schema")
    assert unready.status_code == 503 and "catalog" not in unready.text and "layout" not in unready.text
    assert client.get("/v1/schema").json() == {"tables": []} and len(attempts) == 3
    assert client.get("/healthz").json() == {"ok": True}
    client.get("/v1/schema")
    assert len(attempts) == 3  # built once, kept


def test_serve_http_waits_between_attempts_to_build_its_runtime(monkeypatch):
    import mnemiq.server.app as server_app
    from mnemiq.config import ManifestError

    monkeypatch.setattr(server_app, "_RETRY_AFTER_S", 3600)
    client, attempts = _serving(monkeypatch, [ManifestError("refused"), _Runtime()])
    assert client.get("/v1/schema").status_code == 503 and len(attempts) == 1


def test_serve_http_still_stops_at_startup_on_a_failure_that_is_not_the_deployments_setup(monkeypatch):
    with pytest.raises(OSError):
        _serving(monkeypatch, [OSError("disk full")])

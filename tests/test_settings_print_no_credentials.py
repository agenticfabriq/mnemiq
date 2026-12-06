"""A setting that can hold a credential never prints.

The settings' repr and str leave out every setting named like a credential (a key, token, password or secret), each DSN
and each URL (a URL can carry a user and password, or a key in its query), and so does the repr of anything holding one
of them. A message, a log line or a record that names one of those URLs names it as `shown_url` shows it: no user,
password or credential query parameter, and nothing at all where no reading can tell which part is the password. A
Verity endpoint holding a user or password, which no request could use, is refused. The code that connects still reads
each value as it was set.
"""

from __future__ import annotations

import io
import json
import logging
from urllib.parse import parse_qs, urlsplit

import pytest

from mnemiq.config import _LOCAL_ONLY_CHECKED_URL_FIELDS, Settings, SourceSpec, names_a_credential

def _names_host(text: str, host: str) -> bool:
    """Whether `text` names a URL whose host is `host`: each word read as a URL, its quotes and brackets taken off."""
    return any(urlsplit(word.strip("'\"()[],")).hostname == host for word in text.split())


# Every setting that can hold a credential: its kind, a value carrying one, and the part of it that must never show.
# One URL holds its password with a raw `?`, so no reading of it can tell where the password ends.
WITHHELD = {
    "pg_dsn": ("DSN", "postgresql://reader:pw-pg-dsn@db.example.com/src", "pw-pg-dsn"),
    "control_dsn": ("DSN", "host=ctl.example.com dbname=control user=svc password=pw-control-dsn", "pw-control-dsn"),
    "oracle_password": ("password", "pw-oracle-source", "pw-oracle-source"),
    "oracle_wallet_password": ("password", "pw-oracle-wallet", "pw-oracle-wallet"),
    "llm_api_key": ("API key", "key-llm-api", "key-llm-api"),
    "embed_api_key": ("API key", "key-embed-api", "key-embed-api"),
    "verify_api_key": ("API key", "key-verify-api", "key-verify-api"),
    "metric_api_key": ("API key", "key-metric-api", "key-metric-api"),
    "verity_client_secret": ("client secret", "secret-verity-client", "secret-verity-client"),
    "openwebui_jwt_secret": ("signing secret", "secret-openwebui-jwt-" + "j" * 16, "secret-openwebui-jwt-"),
    "openwebui_connection_key": ("token", "token-openwebui-connection-" + "c" * 16, "token-openwebui-connection-"),
    "llm_base_url": ("URL", "https://chat:pw-llm-url@llm.example.com/v1", "pw-llm-url"),
    "embed_base_url": ("URL", "https://embed.example.com/v1?api_key=key-embed-url", "key-embed-url"),
    "verify_base_url": ("URL", "https://judge:pw-verify-url?raw@judge.example.com/v1", "pw-verify-url"),
    "metric_base_url": ("URL", "https://metric.example.com/v1?token=token-metric-url", "token-metric-url"),
    "verity_records_url": ("URL", "https://vr:pw-records-url@verity.example.com/api/semantic/records/open",
                           "pw-records-url"),
    "verity_traces_url": ("URL", "https://verity.example.com/api/traces/batch?sig=sig-traces-url", "sig-traces-url"),
    "verity_token_url": ("URL", "https://kc:pw-token-url@kc.example.com/realms/r/protocol/openid-connect/token",
                         "pw-token-url"),
    "oidc_jwks_url": ("URL", "https://kc.example.com/realms/r/certs?auth=auth-jwks-url", "auth-jwks-url"),
    "oidc_end_session_url": ("URL", "https://so:pw-end-session@kc.example.com/logout", "pw-end-session"),
    "superset_mcp_url": ("URL", "https://ss:pw-superset-url@superset.example.com/mcp", "pw-superset-url"),
}
# Named like a credential (`names_a_credential`), and holding none.
SHOWN = {
    "openwebui_connection_key_header": "the NAME of the header the connection key rides in",
    "authz_path": "the access policy's file path (`auth` names a credential as a URL's query parameter)",
}


@pytest.fixture(autouse=True)
def _no_environment(monkeypatch):
    """Settings from the values a test gives and nothing else."""
    import os

    for name in [n for n in os.environ if n.startswith("MNEMIQ_")]:
        monkeypatch.delenv(name)


VALUES = {name: value for name, (_, value, _) in WITHHELD.items()}


def _everything() -> Settings:
    return Settings(**VALUES)


def _holds_none(text: str) -> bool:
    return not [name for name, (_, _, secret) in WITHHELD.items() if secret in text]


# --- the settings, and any copy of them -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(WITHHELD))
def test_the_settings_print_no_credential(name):
    settings = _everything()
    secret = WITHHELD[name][2]
    for shown in (repr(settings), str(settings), f"{settings}", f"{settings!r}", repr([settings])):
        assert secret not in shown, name
    assert getattr(settings, name) == WITHHELD[name][1]   # read as set: what connects gets it whole


def test_every_setting_named_for_a_credential_or_holding_a_url_or_dsn_is_withheld_and_no_other():
    # A new setting is classified here: named like a credential, as `names_a_credential` reads a name (a key, token,
    # auth, password or secret), or a URL or DSN, it is withheld unless SHOWN says why not. `oidc_issuer` and the
    # audiences are shown: identifiers every token carries.
    withheld = {name for name, field in Settings.model_fields.items() if not field.repr}
    assert withheld == set(WITHHELD)
    named = {name for name in Settings.model_fields if name.endswith(("_url", "_dsn")) or names_a_credential(name)}
    assert named - set(SHOWN) == withheld
    assert set(SHOWN) <= named   # each reason still answers for a setting that needs one
    assert set(_LOCAL_ONLY_CHECKED_URL_FIELDS) <= withheld   # every URL the engine itself calls


def test_a_copy_of_the_settings_prints_no_credential(tmp_path):
    from mnemiq.sweep.config import _EnvFileOnly

    settings = _everything()
    env = tmp_path / "deployment.env"
    env.write_text("".join(f"MNEMIQ_{name.upper()}='{value}'\n" for name, value in VALUES.items()))
    copies = [settings.model_copy(update={"llm_model": "m"}), settings.model_copy(deep=True),
              Settings.model_construct(**VALUES), _EnvFileOnly(_env_file=str(env), _env_file_encoding="utf-8")]
    for copy in copies:
        assert _holds_none(repr(copy)) and _holds_none(str(copy)), type(copy).__name__
        assert all(getattr(copy, name) == value for name, value in VALUES.items())


def test_a_profile_prints_no_credential(tmp_path, monkeypatch):
    from mnemiq.profiles import load_profiles

    monkeypatch.setenv("TEST_PROFILE_KEY", "key-profile-chat")
    path = tmp_path / "profiles.toml"
    path.write_text('default = "p"\n[profiles.p]\nllm_base_url = "https://pc:pw-profile-url@chat.example.com/v1"\n'
                    'api_key_env = "TEST_PROFILE_KEY"\n')
    profiles, default = load_profiles(Settings(profiles_path=str(path), **VALUES))
    shown = repr(profiles)
    assert "pw-profile-url" not in shown and "key-profile-chat" not in shown and _holds_none(shown)
    resolved = profiles[default].settings
    assert resolved.llm_api_key == "key-profile-chat"   # the profile's own key, read whole
    assert resolved.llm_base_url == "https://pc:pw-profile-url@chat.example.com/v1"


def test_a_source_prints_no_connection_string(tmp_path):
    spec = _everything().source_specs()[0]
    assert "pw-pg-dsn" not in repr(spec) and spec.target == WITHHELD["pg_dsn"][1]
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id": "s", "kind": "postgres", "target": "postgresql://r:pw-manifest@h/db",
                                     "catalog": "src", "schema": "public"}]))
    specs = Settings(sources_path=str(manifest)).source_specs()
    assert "pw-manifest" not in repr(specs) and specs[0].target == "postgresql://r:pw-manifest@h/db"
    assert repr(SourceSpec(id="s", kind="duckdb", target="/data/x.duckdb", catalog="c", schema="main")).startswith(
        "SourceSpec(id='s', kind='duckdb', catalog='c', schema='main'")


def test_the_identity_configuration_prints_no_credential():
    from mnemiq.auth.config import auth_config_from_settings

    jwt_secret, key = WITHHELD["openwebui_jwt_secret"][1], WITHHELD["openwebui_connection_key"][1]
    jwks = WITHHELD["oidc_jwks_url"][1]
    # Public parameters only (one carrying a credential is refused), and sent to the browser whole.
    end_session = "https://kc.example.com/logout?client_id=wb-end-session"
    config = auth_config_from_settings(
        Settings(tenant="t", oidc_issuer="https://kc.example.com/realms/r", oidc_audience="mnemiq", oidc_jwks_url=jwks,
                 openwebui_jwt_secret=jwt_secret, openwebui_connection_key_header="X-Mnemiq-Connection",
                 openwebui_connection_key=key, oidc_end_session_url=end_session),
        validate_map=lambda *args, **kwargs: None)
    shown = repr(config)
    assert "secret-openwebui-jwt-" not in shown and "token-openwebui-connection-" not in shown
    assert "auth-jwks-url" not in shown and "wb-end-session" not in shown
    # The doors verify with the values as set, and the browser is sent the end-session URL as set.
    assert config.openwebui.secret == jwt_secret.encode() and config.binding[1] == key.encode()
    assert config.oidc.jwks_url == jwks and config.end_session_url == end_session


# --- each message, log line and record that names a credential setting's value ---------------------------------------


@pytest.mark.parametrize("url", [
    "https://tok-user:pw-raw?q@api.example.com/v1",      # a raw `?` in the password
    "https://tok-user:pw-raw#h@api.example.com/v1",      # a raw `#`
    "https://tok-user℀:pw-raw?q@api.example.com/v1",  # and a netloc whose parse error quotes it
])
def test_a_local_only_refusal_names_an_endpoint_whose_password_cannot_be_placed_without_it(monkeypatch, url):
    monkeypatch.setattr("mnemiq.duckdb_extensions.check_extensions", lambda names: list(names))
    with pytest.raises(RuntimeError) as refused:
        Settings(local_only=True, llm_base_url=url, llm_api_key="k").assert_local_only()
    said = str(refused.value)
    assert "llm_base_url='(unreadable url)'" in said
    assert "pw-raw" not in said and "tok-user" not in said   # nor the host a parser reads from inside them


def test_the_end_session_refusal_names_the_url_without_its_credentials():
    from mnemiq.auth.config import AuthConfigError, check_end_session_url

    with pytest.raises(AuthConfigError) as refused:
        check_end_session_url(WITHHELD["oidc_end_session_url"][1])
    said = str(refused.value)
    assert "it carries a user name (got 'https://kc.example.com/logout')" in said
    assert "pw-end-session" not in said and "so:" not in said


@pytest.mark.parametrize("url", ["https://ss:pw-superset-url@superset.example.com/mcp?x=1",
                                 "https://ss:pw-superset-url?raw@superset.example.com/mcp"])
def test_the_superset_url_refusal_names_the_url_without_its_credentials(url):
    from mnemiq.superset.settings import SupersetConfigError, check_superset_enrichment

    with pytest.raises(SupersetConfigError) as refused:
        check_superset_enrichment(Settings(superset_mcp_url=url, superset_database_id=1))
    said = str(refused.value)
    assert "MNEMIQ_SUPERSET_MCP_URL" in said and "pw-superset-url" not in said


class _Page(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_certified_pull_logs_its_url_without_its_credentials(tmp_path, monkeypatch, caplog):
    # Not the /open endpoint, so the pull warns about it; and a server repeating its cursor, so the pull stops and
    # names the page it would ask for again. Both name the URL; neither shows its password or its token.
    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    url = "https://verity.example.com/api/semantic/records?token=token-records-url&tenant=acme"
    sent = []

    def urlopen(request, timeout=0):
        sent.append(request.full_url)
        return _Page(json.dumps({"records": [], "watermark": "w1", "next_cursor": "stuck"}).encode())

    monkeypatch.setattr(verity_http, "urlopen", urlopen)
    with caplog.at_level(logging.WARNING, logger="mnemiq.enrichment.certified"):
        fetch_certified_records(Settings(verity_records_url=url, verity_watermark_path=str(tmp_path / "w.json")))
    said = [record.getMessage() for record in caplog.records]
    assert [m for m in said
            if m.startswith("verity_records_url 'https://verity.example.com/api/semantic/records?tenant=acme'")]
    assert [m for m in said if "cursor is not advancing" in m and _names_host(m, "verity.example.com")]
    assert not [m for m in said if "token-records-url" in m]
    assert sent and all(page.startswith(url) for page in sent)   # the pull itself asks with the URL as set


def test_the_answer_log_records_a_profile_without_its_credentials(tmp_path):
    from mnemiq.observability.answer_log import AnswerLog
    from mnemiq.profiles import resolved_view

    settings = _everything()
    log = tmp_path / "answers.jsonl"
    AnswerLog(str(log), include_text=False).record_profile("p", "v1", resolved_view(settings, "duckdb"), "c0ffee")
    written = log.read_text()
    assert written and _holds_none(written)
    assert "https://llm.example.com/v1" in written and "(unreadable url)" in written


def test_the_env_example_and_the_settings_reference_show_no_value_for_a_credential_setting():
    from mnemiq.settings_reference import reference_text, rows, section

    lines = {line.split("=", 1)[0]: line.split("=", 1)[1] for line in Settings.env_example().splitlines()
             if line.startswith("MNEMIQ_")}
    reference = rows(section(reference_text(), "Profile settings")) | rows(section(reference_text(),
                                                                                   "Deployment settings"))
    for name in WITHHELD:
        assert lines[f"MNEMIQ_{name.upper()}"].startswith("  #"), name   # empty: a default never holds one
        assert reference[name][0] == "unset", name


def _records_pull(sent, term="d1"):
    record = {**_RECORD, "payload": {**_RECORD["payload"], "term": term}}

    def urlopen(request, timeout=0):
        sent.append(request.full_url)
        return _Page(json.dumps({"records": [record], "watermark": "w1"}).encode())
    return urlopen


_RECORD = {"envelope": {"object_type": "definition", "object_id": "d1", "version": "v1", "source_system": "pg"},
           "payload": {"id": "d1", "term": "d1", "domain": "ops", "definition": "d"}}
# A records URL carries a credential only in its query now: one holding a user or password is refused.
_FEED = "https://verity.example.com/api/semantic/records/open"
_CREDENTIAL_RECORDS_URL = f"{_FEED}?token=token-records&tenant=acme"


def _sidecar(path, sources: dict[str, str]) -> None:
    """A sidecar as an engine before this one wrote it: each source keyed by its records URL as set."""
    from mnemiq.enrichment.certified import _now_iso

    path.write_text(json.dumps({"version": 1, "sources": {
        url: {"watermark": watermark, "synced_at": _now_iso(), "records": [_RECORD]}
        for url, watermark in sources.items()}}))


def _holds_no_trace_of(written: bytes, *secrets: str) -> bool:
    """Neither the secret nor its digest: each URL and token, and every common hex digest of either, whole or cut."""
    import hashlib

    for secret in secrets:
        digests = [hashlib.new(name, secret.encode()).hexdigest() for name in ("md5", "sha1", "sha256")]
        if secret.encode() in written or any(digest[:8].encode() in written for digest in digests):
            return False
    return True


def _pull(monkeypatch, url: str, sidecar, watermark: str, term: str):
    """One records pull of `url` against a server answering one record named `term`: what it asked, and what it got."""
    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    sent: list[str] = []
    record = {**_RECORD, "payload": {**_RECORD["payload"], "term": term}}
    monkeypatch.setattr(verity_http, "urlopen", lambda request, timeout=0: sent.append(request.full_url) or _Page(
        json.dumps({"records": [record], "watermark": watermark}).encode()))
    got = fetch_certified_records(Settings(verity_records_url=url, verity_watermark_path=str(sidecar)))
    return sent, [r.payload.term for r in got.records]


@pytest.mark.parametrize("first, second", [
    (f"{_FEED}?design=a", f"{_FEED}?design=b"),             # a parameter that merely contains `sig`
    (f"{_FEED}?scope_key=sales", f"{_FEED}?scope_key=hr"),  # one that merely contains `key`
    (f"{_FEED}?token=token-a", f"{_FEED}?token=token-b"),   # two tokens, which may scope what each feed returns
    (_FEED, f"{_FEED}?token=token-b"),                      # a public feed and a tokened one
])
def test_two_feeds_one_holding_what_looks_like_a_credential_never_share_a_sidecar_entry(first, second, tmp_path,
                                                                                        monkeypatch):
    # A URL whose shown form differs from it is pulled whole and never cached, so the second feed never asks for a
    # delta since the first's watermark, nor serves the first's records.
    sidecar = tmp_path / "w.json"
    _pull(monkeypatch, first, sidecar, "wA", "from-a")
    sent, terms = _pull(monkeypatch, second, sidecar, "wB", "from-b")
    assert not [page for page in sent if "since=" in page] and terms == ["from-b"]
    if first == _FEED:   # the public feed is cached under its own URL, and only it
        written = sidecar.read_bytes()
        assert list(json.loads(written)["sources"]) == [_FEED] and _holds_no_trace_of(written, "token-b")
    else:                # neither is: nothing is written
        assert not sidecar.exists()


def test_a_records_url_with_a_credential_is_pulled_whole_every_run_and_writes_nothing(tmp_path, monkeypatch):
    sidecar = tmp_path / "w.json"
    for _ in range(2):
        sent, terms = _pull(monkeypatch, _CREDENTIAL_RECORDS_URL, sidecar, "w1", "d1")
        assert sent[0].startswith(_CREDENTIAL_RECORDS_URL) and "since=" not in sent[0] and terms == ["d1"]
    assert not sidecar.exists()


def test_an_entry_an_earlier_engine_keyed_by_a_credential_is_dropped_not_read(tmp_path, monkeypatch):
    # Keyed by the URL as set: never read again (a full pull, not a delta since w0), and gone from the file, a source
    # under a user and password with it; a credential-free neighbour is left as it was.
    sidecar = tmp_path / "w.json"
    neighbour = "https://other.example.com/api/semantic/records/open"
    _sidecar(sidecar, {_CREDENTIAL_RECORDS_URL: "w0", "https://vr:pw-old@verity.example.com/feed": "w9",
                       neighbour: "wN"})
    sent, _ = _pull(monkeypatch, _CREDENTIAL_RECORDS_URL, sidecar, "w1", "d1")
    assert "since=" not in sent[0]
    written = sidecar.read_bytes()
    assert _holds_no_trace_of(written, "token-records", "pw-old", _CREDENTIAL_RECORDS_URL)
    assert list(json.loads(written)["sources"]) == [neighbour]
    assert json.loads(written)["sources"][neighbour]["watermark"] == "wN"


def test_a_records_url_holding_a_user_or_password_never_reaches_the_sidecar(tmp_path, monkeypatch, caplog):
    # Refused before the sidecar is read or written, even with a seam that would answer.
    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    sent: list[str] = []
    monkeypatch.setattr(verity_http, "urlopen", _records_pull(sent))
    with caplog.at_level(logging.WARNING):
        got = fetch_certified_records(Settings(verity_records_url="https://vr:pw-records?raw@verity.example.com/x",
                                               verity_watermark_path=str(tmp_path / "w.json")))
    assert not got.available and not sent and not (tmp_path / "w.json").exists()
    assert "verity_records_url '(unreadable url)' is not a URL that can be read" in caplog.text
    assert "pw-records" not in caplog.text


def test_a_records_url_without_a_credential_keeps_its_key_and_is_not_pulled_again(tmp_path, monkeypatch):
    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    url = f"{_FEED}?tenant=acme"
    sidecar = tmp_path / "w.json"
    _sidecar(sidecar, {url: "w0", _CREDENTIAL_RECORDS_URL: "wX"})   # beside an entry an earlier engine keyed by a token
    sent: list[str] = []
    monkeypatch.setattr(verity_http, "urlopen", _records_pull(sent))
    fetch_certified_records(Settings(verity_records_url=url, verity_watermark_path=str(sidecar)))
    assert "since=w0" in sent[0]   # its delta, as before
    written = sidecar.read_bytes()
    assert list(json.loads(written)["sources"]) == [url] and _holds_no_trace_of(written, "token-records")


def test_a_verity_url_holding_a_user_or_password_is_refused_at_startup(tmp_path, monkeypatch, capsys):
    from mnemiq.cli import main

    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    monkeypatch.setenv("MNEMIQ_VERITY_RECORDS_URL", WITHHELD["verity_records_url"][1])
    monkeypatch.setenv("MNEMIQ_VERITY_TOKEN_URL", "https://tok-only@kc.example.com/token")   # a user alone
    monkeypatch.setenv("MNEMIQ_VERITY_TRACES_URL", "https://vt:pw-traces?raw@verity.example.com/api/traces/batch")
    assert main(["metrics"]) == 2
    said = capsys.readouterr()
    assert "verity_records_url='https://verity.example.com/api/semantic/records/open'" in said.err
    assert "verity_token_url='https://kc.example.com/token'" in said.err
    assert "verity_traces_url='(unreadable url)'" in said.err
    assert not [m for m in ("pw-records-url", "tok-only", "pw-traces", "vr:", "vt:") if m in said.err + said.out]


@pytest.mark.parametrize("url", [
    "https://verity.example.com/api/semantic/records/open?token=token-query",   # a token in the query
    "http://[::1]:8080/api/semantic/records/open",                              # an IPv6 address with a port
    "https://verity.example.com/api/models/m@v2/records",                       # an `@` in the path
    "HTTPS://verity.example.com/api/semantic/records/open",                     # a scheme in capitals
    "http://%6cocalhost/api/team@west/records/open",   # an encoded host and an `@` in the path: urllib sends no user
    "https://verity.example.com/api/traces/batch#d\u00e9j\u00e0 vu",   # a fragment, which urllib never sends
    "https://verity.example.com:8%30/api/semantic/records/open",       # a port urllib decodes, to 80
])
def test_a_verity_url_urllib_can_call_passes_the_startup_check(url, tmp_path, monkeypatch, capsys):
    from mnemiq.cli import main
    from mnemiq.config import VERITY_URL_FIELDS

    for name in VERITY_URL_FIELDS:
        Settings(**{name: url}).assert_verity_urls()
        monkeypatch.setenv(f"MNEMIQ_{name.upper()}", url)
    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    assert main(["metrics"]) == 0
    assert "cannot be called as written" not in capsys.readouterr().err


@pytest.mark.parametrize("url, shown, problem", [
    ("verity.example.com/api/semantic/records/open?token=tok-schemeless", "verity.example.com/api/semantic/records/open",
     "is not an http or https URL"),
    ("ftp://verity.example.com/records?token=tok-schemeless", "ftp://verity.example.com/records",
     "is not an http or https URL"),
    # http.client would refuse each of these quoting its request line, the token with it.
    ("https://verity.example.com/api/semantic records/open?token=tok-schemeless",
     "https://verity.example.com/api/semantic records/open", "holds whitespace or a control character in what is sent"),
    ("https://verity.example.com/api/semantic/records/open\x7f?token=tok-schemeless",
     "https://verity.example.com/api/semantic/records/open\x7f", "holds whitespace or a control character in what is sent"),
    ("https://verity.example.com:port/api/semantic/records/open?token=tok-schemeless",
     "https://verity.example.com:port/api/semantic/records/open", "is not a URL that can be read"),
    ("https://\uff56erity.example.com/api/semantic/records/open?token=tok-schemeless",   # a fullwidth letter in the host
     "https://\uff56erity.example.com/api/semantic/records/open",
     "holds a character outside ASCII, which urllib cannot send: write a host in its xn-- form"),
    # urllib cuts the fragment at the LAST `#`: what comes before it is sent.
    ("https://verity.example.com/api/semantic/records/open?token=tok-schemeless#d\u00e9j\u00e0#vu",
     "https://verity.example.com/api/semantic/records/open#d\u00e9j\u00e0#vu", "holds a character outside ASCII"),
])
def test_a_verity_url_urllib_cannot_send_as_written_is_refused_at_startup(url, shown, problem, tmp_path, monkeypatch,
                                                                         capsys):
    from mnemiq.cli import main

    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    monkeypatch.setenv("MNEMIQ_VERITY_RECORDS_URL", url)
    assert main(["metrics"]) == 2
    said = capsys.readouterr()
    assert f"verity_records_url={shown!r} {problem}" in said.err
    assert "tok-schemeless" not in said.err + said.out


SCHEMELESS = "verity.example.com/api/semantic/records/open?token=tok-schemeless"


def test_a_url_urllib_cannot_call_is_refused_before_a_request_is_built():
    from mnemiq import verity_http

    import urllib.request

    for url in (SCHEMELESS, "https://vr:pw-built@verity.example.com/x"):
        with pytest.raises(verity_http.UrlRefused) as refused:
            verity_http.build_request(url)
        assert "tok-schemeless" not in str(refused.value) and "pw-built" not in str(refused.value)
    with pytest.raises(verity_http.UrlRefused):   # and at the seam, for a request built some other way
        verity_http.urlopen(urllib.request.Request("https://vr:pw-built@verity.example.com/x"), timeout=1)


def test_no_verity_caller_quotes_a_schemeless_url(tmp_path, caplog):
    # Each builds its request inside the handler that holds a failure, so urllib never sees the URL (the trace sink's
    # case is in tests/test_verity_trace_sink.py).
    from mnemiq.enrichment import certified, verity_auth

    verity_auth.reset_token_cache()
    with caplog.at_level(logging.DEBUG):
        assert verity_auth.access_token(Settings(verity_token_url=SCHEMELESS, verity_client_id="c",
                                                 verity_client_secret="secret-verity-client")) is None
        assert certified._get_records(Settings(), SCHEMELESS) is None   # the page fetch itself, past the pull's check
        assert not certified.fetch_certified_records(Settings(
            verity_records_url=SCHEMELESS, verity_watermark_path=str(tmp_path / "w.json"))).available
    verity_auth.reset_token_cache()
    assert "tok-schemeless" not in caplog.text
    assert caplog.text.count("is not an http or https URL") == 3


@pytest.mark.parametrize("url", ["http://kc:pw-noport@localhost/token",     # urllib's error quotes the password
                                 "http://127.0.0.1:notaport/token"])         # one http.client raises for, no password
def test_the_token_exchange_fails_soft_and_quotes_no_password(url, caplog):
    from mnemiq.enrichment import verity_auth

    verity_auth.reset_token_cache()
    with caplog.at_level(logging.DEBUG):
        token = verity_auth.access_token(Settings(verity_token_url=url, verity_client_id="c",
                                                  verity_client_secret="secret-verity-client"))
    verity_auth.reset_token_cache()
    assert token is None
    assert "token acquisition failed" in caplog.text and "pw-noport" not in caplog.text


@pytest.mark.parametrize("url, said", [
    ("http://vr:pw-noport@localhost/api/semantic/records/open", "carries a user or password"),
    ("http://127.0.0.1:notaport/api/semantic/records/open", "is not a URL that can be read"),
])
def test_the_records_pull_fails_soft_and_quotes_no_password(url, said, tmp_path, caplog):
    from mnemiq.enrichment.certified import fetch_certified_records

    with caplog.at_level(logging.DEBUG):
        got = fetch_certified_records(Settings(verity_records_url=url, verity_watermark_path=str(tmp_path / "w.json")))
    assert not got.available
    assert said in caplog.text and "pw-noport" not in caplog.text


@pytest.mark.parametrize("script, argv", [
    # A stray space before a scheme: read as a DSN, ` https` is no web scheme, and the user before its `@` was kept.
    ("measure_proposals", ["--questions", "{questions}", "--without-url", _CREDENTIAL_RECORDS_URL, "--with-url",
                           " https://tok-with-url@verity.example.com/api/proposals/measurements/m1/records",
                           "--store-dir", "{dir}", "--out", "{dir}/out.json"]),
    ("part2_ablation", ["--golden", "g.json", "--control", "c.json", "--records-url", _CREDENTIAL_RECORDS_URL,
                        "--traces-url", " https://tok-traces-url@verity.example.com/api/traces/batch?sig=sig-traces-url",
                        "--store-dir", "{dir}"]),
])
def test_the_measurement_scripts_print_their_feeds_without_credentials(script, argv, tmp_path, monkeypatch, capsys):
    import importlib

    module = importlib.import_module(f"scripts.{script}")
    questions = tmp_path / "cases.jsonl"
    questions.write_text(json.dumps({"id": "q1", "question": "how many claims?", "answerable": False}) + "\n")

    def stop(*args, **kwargs):
        raise SystemExit("stopped before the run")

    monkeypatch.setattr(module, "run_measurement" if script == "measure_proposals" else "run_ablation", stop)
    if script == "part2_ablation":
        monkeypatch.setattr(module, "load_golden", lambda path: [])
    monkeypatch.setattr("sys.argv", [script, *[a.format(questions=questions, dir=tmp_path) for a in argv]])
    with pytest.raises(SystemExit, match="stopped before the run"):
        module.main()
    printed = capsys.readouterr().out
    assert _names_host(printed, "verity.example.com")
    assert not [m for m in ("pw-records-url", "token-records", "tok-with-url", "tok-traces-url", "sig-traces-url")
                if m in printed]


def test_whitespace_at_the_ends_of_a_verity_url_is_stripped_as_urllib_strips_it(tmp_path, monkeypatch):
    # urllib reads a URL with its ends stripped, so a setting with a stray space at either end works as it always did;
    # whitespace inside one is still refused.
    from mnemiq import verity_http
    from mnemiq.enrichment import verity_auth
    from mnemiq.enrichment.certified import fetch_certified_records

    Settings(verity_records_url=f" {_FEED} ", verity_token_url=" https://kc.example.com/token\n").assert_verity_urls()
    with pytest.raises(RuntimeError, match="holds whitespace or a control character in what is sent"):
        Settings(verity_records_url=f"{_FEED}/ x").assert_verity_urls()
    sent: list[str] = []

    def urlopen(request, timeout=0):
        sent.append(request.full_url)
        if "token" in request.full_url:
            return _Page(json.dumps({"access_token": "t", "expires_in": 600}).encode())
        return _Page(json.dumps({"records": [_RECORD], "watermark": "w1"}).encode())

    monkeypatch.setattr(verity_http, "urlopen", urlopen)
    verity_auth.reset_token_cache()
    settings = Settings(verity_records_url=f" {_FEED}\t", verity_watermark_path=str(tmp_path / "w"),
                        verity_token_url="https://kc.example.com/token ", verity_client_id="c",
                        verity_client_secret="secret-verity-client")
    got = fetch_certified_records(settings)
    assert got.available and len(got.records) == 1
    assert sent == ["https://kc.example.com/token", f"{_FEED}?limit=500"]
    assert list(json.loads((tmp_path / "w").read_text())["sources"]) == [f" {_FEED}\t"]   # keyed as written, as ever
    fetch_certified_records(settings)   # and read back under that key: a delta
    verity_auth.reset_token_cache()
    assert sent[-1] == f"{_FEED}?since=w1&limit=500"


# --- what a failed Verity call, and a model client's own HTTP library, write in the log ---------------------------------

_TOKEN_URL = "https://kc.example.com/realms/r/protocol/openid-connect/token?key=tok-transport"
_RECORDS_TOKEN_URL = f"{_FEED}?token=tok-transport"


def _failing(kind: str, url: str):
    """A Verity seam that fails the way urllib and http.client do, each quoting the URL and its token."""
    import http.client
    import urllib.error

    def urlopen(request, timeout=0):
        if kind == "url":
            raise urllib.error.URLError(f"cannot reach {url}")
        if kind == "http.client":
            raise http.client.InvalidURL(f"URL can't contain control characters. {url!r}")
        raise urllib.error.HTTPError(url, 400, f"Bad Request for {url}", {}, io.BytesIO(json.dumps({
            "status": "refused", "code": "invalid_query_parameters",
            "message": f"no such parameter in {url}: token=tok-transport"}).encode()))
    return urlopen


@pytest.mark.parametrize("kind", ["url", "http.client", "http"])
def test_a_failed_token_exchange_logs_its_kind_and_endpoint_never_the_token(kind, monkeypatch, caplog):
    from mnemiq import verity_http
    from mnemiq.enrichment import verity_auth

    monkeypatch.setattr(verity_http, "urlopen", _failing(kind, _TOKEN_URL))
    verity_auth.reset_token_cache()
    with caplog.at_level(logging.DEBUG):
        assert verity_auth.access_token(Settings(verity_token_url=_TOKEN_URL, verity_client_id="c",
                                                 verity_client_secret="secret-verity-client")) is None
    verity_auth.reset_token_cache()
    assert "token acquisition failed at https://kc.example.com/realms/r/protocol/openid-connect/token (" in caplog.text
    assert "tok-transport" not in caplog.text


@pytest.mark.parametrize("kind", ["url", "http.client", "http"])
def test_a_failed_records_pull_logs_its_kind_and_endpoint_never_the_token(kind, tmp_path, monkeypatch, caplog):
    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    monkeypatch.setattr(verity_http, "urlopen", _failing(kind, _RECORDS_TOKEN_URL))
    with caplog.at_level(logging.DEBUG):
        fetch_certified_records(Settings(verity_records_url=_RECORDS_TOKEN_URL,
                                         verity_watermark_path=str(tmp_path / "w.json")))
    assert f"verity records unreachable at {_FEED}?limit=500 (" in caplog.text
    assert "tok-transport" not in caplog.text
    if kind == "http":   # Verity's refusal code reaches the operator; its words do not
        assert "verity's refusal code: invalid_query_parameters" in caplog.text
        assert "no such parameter" not in caplog.text


def test_a_verity_refusal_is_logged_by_its_status_and_code_never_its_body(tmp_path, monkeypatch, caplog):
    # The body is the server's to write: it can echo the request's bearer token, a token from its query too short for
    # any rule to look for, or a signed URL of its own. Only its status and a structured error code reach the log.
    import urllib.error

    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    url = f"{_FEED}?token=q7z"

    def refuse(request, timeout=0):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(json.dumps({
            "status": "refused", "code": "unauthorized",
            "message": "Bearer tok-bearer-echo is not valid for q7z: try https://signed.example/x?sig=sig-server",
        }).encode()))

    monkeypatch.setattr(verity_http, "urlopen", refuse)
    with caplog.at_level(logging.WARNING):
        fetch_certified_records(Settings(verity_records_url=url, verity_watermark_path=str(tmp_path / "w")))
    assert f"verity records unreachable at {_FEED}?limit=500 (HTTP 401)" in caplog.text
    assert "verity's refusal code: unauthorized" in caplog.text
    assert not [m for m in ("tok-bearer-echo", "q7z", "sig-server", "signed.example") if m in caplog.text]


def test_a_verity_endpoint_padded_and_schemeless_is_read_as_the_url_setting_it_is(tmp_path, monkeypatch, caplog):
    # Read as a DSN, whitespace kept such a value whole; read as the URL setting it is, its token comes out.
    from mnemiq import verity_http
    from mnemiq.enrichment import verity_auth
    from mnemiq.enrichment.certified import _cacheable, fetch_certified_records

    padded = " service.test/token?token=tok-padded "
    with pytest.raises(verity_http.UrlRefused) as refused:
        verity_http.build_request(padded)
    assert "tok-padded" not in str(refused.value)
    assert not _cacheable(padded) and _cacheable(f" {_FEED} ")   # a clean key, padded, stays as written
    verity_auth.reset_token_cache()
    with caplog.at_level(logging.WARNING):
        verity_auth.access_token(Settings(verity_token_url=" https://tok-user@kc.example.com/token",
                                          verity_client_id="c", verity_client_secret="secret-verity-client"))
    verity_auth.reset_token_cache()
    assert "token acquisition failed at https://kc.example.com/token (" in caplog.text and "tok-user" not in caplog.text
    with caplog.at_level(logging.WARNING):   # whitespace inside it as well: read as a DSN, it was kept whole
        fetch_certified_records(Settings(verity_records_url=" service.test/rec ords?token=tok-padded ",
                                         verity_watermark_path=str(tmp_path / "x.json")))
    assert "verity_records_url 'service.test/rec ords' holds whitespace" in caplog.text
    assert "tok-padded" not in caplog.text
    sidecar = tmp_path / "w.json"   # an earlier engine's entry under such a key is dropped when the sidecar is opened
    _sidecar(sidecar, {_FEED: "w0", " service.test/records?token=tok-padded ": "wX"})

    def down(request, timeout=0):
        raise OSError("connection refused")

    monkeypatch.setattr(verity_http, "urlopen", down)
    fetch_certified_records(Settings(verity_records_url=_FEED, verity_watermark_path=str(sidecar)))
    assert list(json.loads(sidecar.read_text())["sources"]) == [_FEED]


def test_a_refused_redirect_names_its_destination_without_its_token():
    import urllib.request

    from mnemiq import verity_http

    request = urllib.request.Request(_FEED)
    with pytest.raises(Exception) as refused:
        verity_http._RefuseRedirect().redirect_request(request, io.BytesIO(), 302, "Found", {},
                                                        "https://elsewhere.example/records?token=tok-redirect")
    assert "elsewhere.example" in str(refused.value) and "tok-redirect" not in str(refused.value)
    assert verity_http.failure(refused.value) == "HTTP 302, a redirect to https://elsewhere.example/records, refused"


@pytest.fixture
def _no_url_filter():
    """The URL filter taken off the HTTP libraries' loggers, so each test sees that its own client puts it back."""
    from mnemiq import http_logs

    def strip():
        for name in [*logging.root.manager.loggerDict, *http_logs._LIBRARIES]:
            if name.split(".", 1)[0] in http_logs._LIBRARIES:
                logging.getLogger(name).removeFilter(http_logs._FILTER)
    strip()
    yield
    strip()


# A password holding an apostrophe, which ended the URL a pattern read in a log line; a key in the query; a token in a
# fragment written as parameters.
_MODEL_URL = "http://chat:pw'model-url@llm.example.com/v1?api-key=key-model-url#access_token=tok-model-url"
_MODEL_MARKS = ("pw'model-url", "model-url@", "key-model-url", "tok-model-url")


def _answering(reply: dict, status: int = 200, request_id: str = "req_1abc"):
    import httpx

    real = httpx.Client

    class Answering(real):
        def __init__(self, **kwargs):
            super().__init__(transport=httpx.MockTransport(lambda request: httpx.Response(
                status, json=reply, headers={"location": "https://elsewhere.example/x?sig=sig-model-url",
                                             "x-request-id": request_id, "OpenAI-Api-Key": "key-in-a-header",
                                             "x-ratelimit-limit-requests": "60'tok-in-a-limit",
                                             "x-ratelimit-remaining-tokens": "149984"})), **kwargs)
    return Answering


@pytest.fixture
def formatted():
    """Every record as a handler writes it: `logging.Formatter`, an exception's traceback included."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield stream
    root.removeHandler(handler)
    root.setLevel(level)


def _holds_no_mark(text: str) -> bool:
    return not [mark for mark in (*_MODEL_MARKS, "sig-model-url") if mark in text]


def test_the_window_probe_s_http_log_shows_no_credential_of_the_model_url(_no_url_filter, formatted):
    from mnemiq.llm.window import count_on_server

    assert count_on_server(_MODEL_URL, "m", "s", "u", http=_answering({"count": 5, "max_model_len": 100})(),
                           api_key="key-llm-api") == (5, 100)
    said = formatted.getvalue()
    assert "httpx INFO HTTP Request: POST http://llm.example.com/v1" in said and _holds_no_mark(said)


_CHAT = {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "usage": {
    "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}


@pytest.mark.parametrize("status", [200, 401])
def test_an_openai_client_s_formatted_logs_show_no_credential_of_the_model_url(status, _no_url_filter, monkeypatch,
                                                                                formatted):
    # A call that succeeds and one that fails: the failed one's exception, which httpx writes with the request's URL,
    # is named by its type and status, its traceback dropped.
    import httpx

    from mnemiq.llm.client import LLMClient

    # The failed call's request id is not in the form one takes: openai's own `request_id:` line withholds it too.
    request_id = "req_1abc" if status == 200 else "tok-in-a-request-id"
    monkeypatch.setattr(httpx, "Client", _answering(_CHAT if status == 200 else {"error": {"message": "no"}}, status,
                                                    request_id))
    client = LLMClient(Settings(local_only=True, llm_base_url=_MODEL_URL, llm_api_key="key-llm-api"))
    monkeypatch.undo()
    try:
        client._client.with_options(max_retries=0).chat.completions.create(
            model="m", messages=[{"role": "user", "content": "q"}],
            extra_headers={"OpenAI-Api-Key": "key-in-an-option", "Retry-After": "2"})
    except Exception as exc:  # noqa: BLE001 -- the 401, raised by the SDK to its caller
        assert status == 401, exc
    said = formatted.getvalue()
    assert _holds_no_mark(said) and "Traceback" not in said
    # A request option's headers are read the same way.
    assert "key-in-an-option" not in said and "'headers': {'OpenAI-Api-Key': '<withheld>', 'Retry-After': '2'}" in said
    assert "openai._base_client DEBUG Sending HTTP Request: POST http://llm.example.com/v1" in said
    assert f'httpx INFO HTTP Request: POST http://llm.example.com/v1 "HTTP/1.1 {status} ' in said
    assert "'location': '<withheld>'" in said and "tok-in-a-request-id" not in said
    assert ("'x-request-id': 'req_1abc'" in said and "request_id: req_1abc" in said if status == 200
            else "'x-request-id': '<withheld>'" in said and "request_id: <withheld>" in said)
    # By exact name, each value in its own form: a key in a header mnemiq's list does not name, or a limit that is not a
    # number, is withheld; a count of tokens is shown.
    assert "key-in-a-header" not in said and "tok-in-a-limit" not in said
    assert "'openai-api-key': '<withheld>'" in said and "'x-ratelimit-remaining-tokens': '149984'" in said
    if status == 401:
        assert "Encountered httpx.HTTPStatusError (HTTPStatusError, status 401)" in said


def test_no_header_a_log_shows_by_name_is_named_like_a_credential_unless_it_takes_a_count_or_a_duration():
    from mnemiq.config import names_a_credential
    from mnemiq.http_logs import _DIGITS, _DURATION, _SHOWN_HEADERS

    named = sorted(name for name, form in _SHOWN_HEADERS.items()
                   if names_a_credential(name) and form not in (_DIGITS, _DURATION))
    assert not named, named


def test_an_embedder_s_formatted_logs_show_no_credential_of_the_model_url(_no_url_filter, monkeypatch, formatted):
    import httpx

    from mnemiq.llm.embeddings import LLMEmbedder

    monkeypatch.setattr(httpx, "Client", _answering({"object": "list", "model": "e", "data": [
        {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 1,
                                                                                  "total_tokens": 1}}))
    embedder = LLMEmbedder(Settings(local_only=True, embed_base_url=_MODEL_URL, embed_api_key="key-embed-api"))
    monkeypatch.undo()
    embedder.embed(["one text"])
    said = formatted.getvalue()
    assert "httpx INFO HTTP Request" in said and _holds_no_mark(said)


def _filtered(name: str, level: int, msg: str, args=(), exc_info=None) -> str:
    """One record through the filter, formatted as a handler writes it."""
    from mnemiq.http_logs import UrlsShown

    record = logging.LogRecord(name, level, __file__, 1, msg, args, exc_info)
    assert UrlsShown().filter(record)   # never drops a record
    return logging.Formatter("%(message)s").format(record)


def test_the_filter_reads_an_httpx_url_argument_whole():
    import httpx

    said = _filtered("httpx", logging.INFO, 'HTTP Request: %s %s "%s %d %s"',
                     ("GET", httpx.URL(_MODEL_URL), "HTTP/1.1", 200, "OK"))
    assert said == 'HTTP Request: GET http://llm.example.com/v1 "HTTP/1.1 200 OK"'


def test_the_filter_rebuilds_openai_s_request_options_key_by_key():
    said = _filtered("openai._base_client", logging.DEBUG, "Request options: %s", ({
        "method": "post", "url": "https://llm.example.com/v1?api-key=key-model-url/chat",
        "params": {"api-key": "key-model-url", "version": "2"},
        "headers": {"Authorization": "Bearer key-model-url", "X-Custom": "tok-model-url", "content-type": "a/b"},
        "json_data": {"model": "m"}, "unknown_field": "tok-model-url"},))
    assert _holds_no_mark(said)
    assert ("Request options: {'method': 'post', 'url': 'https://llm.example.com/v1', "
            "'params': {'api-key': '<withheld>', 'version': '2'}, 'headers': {'Authorization': '<withheld>', "
            "'X-Custom': '<withheld>', 'content-type': 'a/b'}, 'json_data': {'model': 'm'}, "
            "'unknown_field': '<withheld>'}") == said


def test_the_filter_names_an_exception_by_its_type_and_status_only():
    import httpx

    request = httpx.Request("POST", _MODEL_URL)
    try:
        raise httpx.HTTPStatusError(f"Client error for url '{_MODEL_URL}'", request=request,
                                    response=httpx.Response(401, request=request))
    except httpx.HTTPStatusError:
        import sys

        said = _filtered("openai._base_client", logging.DEBUG, "Encountered httpx.HTTPStatusError",
                         exc_info=sys.exc_info())
    assert said == "Encountered httpx.HTTPStatusError (HTTPStatusError, status 401)"


def test_openai_s_retry_and_unreadable_reply_lines_show_no_credential():
    said = _filtered("openai._base_client", logging.INFO, "Retrying request to %s in %f seconds", (_MODEL_URL, 0.5))
    assert said == "Retrying request to http://llm.example.com/v1 in 0.500000 seconds"
    said = _filtered("openai._response", logging.DEBUG, "Could not read JSON from response data due to %s - %s",
                     (ValueError, ValueError(f"no JSON in a page naming {_MODEL_URL}")))
    assert said == "Could not read JSON from response data due to ValueError - <withheld>"


def test_an_httpcore_trace_line_keeps_its_event_alone():
    said = _filtered("httpcore.http11", logging.DEBUG,
                     "receive_response_headers.complete return_value=(b'HTTP/1.1', 302, b'Found', "
                     "[(b'Location', b'https://elsewhere.example/x?sig=sig-model-url')])")
    assert said == "receive_response_headers.complete"


@pytest.mark.parametrize("name, msg, args", [
    ("httpx", "GET %s from %s", ("x", _MODEL_URL)),                  # a message mnemiq does not know
    ("openai", "Sending HTTP Request: %s %s", ("POST",)),             # a known one whose arguments do not fit
    ("openai._base_client", "Retrying request to %s in %f seconds", (_MODEL_URL, "soon")),   # nor format
    ("httpcore.connection", "Host: " + _MODEL_URL, ()),               # no httpcore event
])
def test_a_record_the_filter_cannot_read_becomes_a_fixed_line(name, msg, args):
    said = _filtered(name, logging.DEBUG, msg, args)
    assert said == f"{name} DEBUG record withheld: not a message mnemiq reads"


def test_the_filter_never_raises_and_withholds_what_it_cannot_read():
    class Unreadable:   # read as the URL it is in its place, and its str fails
        def __str__(self):
            raise RuntimeError("cannot be read")
    said = _filtered("openai._base_client", logging.DEBUG, "Sending HTTP Request: %s %s", ("POST", Unreadable()))
    assert said == "openai._base_client DEBUG record withheld: not a message mnemiq reads"


def test_a_url_setting_is_shown_trimmed_and_never_as_a_keyword_dsn(tmp_path, monkeypatch, capsys):
    # A leading space read ` https` as a scheme that is not the web's, which keeps a user; whitespace inside a value with
    # no scheme read it as a keyword DSN, kept whole. A URL setting is now read trimmed, and as a URL always.
    from mnemiq.cli import main
    from mnemiq.config import shown_url_setting
    from mnemiq.profiles import resolved_view

    monkeypatch.setenv("MNEMIQ_STORE_PATH", str(tmp_path / "store.duckdb"))
    monkeypatch.setenv("MNEMIQ_VERITY_TOKEN_URL", " https://tok-leading-space@kc.example.com/token")
    assert main(["metrics"]) == 2
    said = capsys.readouterr().err
    assert "verity_token_url='https://kc.example.com/token' carries a user or password" in said
    assert "tok-leading-space" not in said
    view = resolved_view(Settings(llm_base_url=" model.example/v1?token=tok-leading", llm_api_key="k",
                                  verify_base_url="model example/v1?token=tok-inner password=pw-inner",
                                  metric_base_url=" http://10.0.0.5:8000/v1"), "duckdb")["settings"]
    assert view["llm_base_url"] == "model.example/v1" and view["verify_base_url"] == "model example/v1"
    assert view["metric_base_url"] == " http://10.0.0.5:8000/v1"   # nothing taken out: as written, as it hashed before
    assert shown_url_setting("host=h password=pw-dsn") == "host=h"   # a password= is still taken out
    # The local-only refusal and the Superset URL refusal read their URL settings the same way.
    from mnemiq.superset.settings import SupersetConfigError, check_superset_enrichment

    offenders = Settings(local_only=True, llm_base_url=" https://tok-local@api.example.com/v1",
                         llm_api_key="k").local_only_offenders()
    assert offenders and not [o for o in offenders if "tok-local" in o]
    with pytest.raises(SupersetConfigError) as refused:
        check_superset_enrichment(Settings(superset_mcp_url=" https://tok-superset@superset.example.com/mcp",
                                           superset_database_id=1))
    assert "(got 'https://superset.example.com/mcp')" in str(refused.value) and "tok-superset" not in str(refused.value)


def test_a_refused_redirect_is_logged_by_its_status_and_destination_never_its_body(tmp_path, monkeypatch, caplog):
    import urllib.request

    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    def urlopen(request, timeout=0):   # urllib's own redirect step, which the seam's handler refuses
        verity_http._RefuseRedirect().redirect_request(
            urllib.request.Request(request.full_url), io.BytesIO(
                b'<a href="https://signed.example/feed?sig=sig-in-body">moved</a>'), 302, "Found", {},
            "https://elsewhere.example/feed?token=tok-destination")

    monkeypatch.setattr(verity_http, "urlopen", urlopen)
    with caplog.at_level(logging.WARNING):
        fetch_certified_records(Settings(verity_records_url=_FEED, verity_watermark_path=str(tmp_path / "w")))
    assert "(HTTP 302, a redirect to https://elsewhere.example/feed, refused)" in caplog.text
    assert "sig-in-body" not in caplog.text and "tok-destination" not in caplog.text


def test_opening_the_sidecar_drops_an_earlier_credential_entry_whatever_the_pull_meets(tmp_path, monkeypatch):
    # A clean feed whose pull fails serves its cached records; the token an earlier engine keyed another feed by goes.
    from mnemiq import verity_http
    from mnemiq.enrichment.certified import fetch_certified_records

    sidecar = tmp_path / "w.json"
    _sidecar(sidecar, {_FEED: "w0", _CREDENTIAL_RECORDS_URL: "wX"})

    def down(request, timeout=0):
        raise OSError("connection refused")

    monkeypatch.setattr(verity_http, "urlopen", down)
    got = fetch_certified_records(Settings(verity_records_url=_FEED, verity_watermark_path=str(sidecar)))
    assert got.available and len(got.records) == 1   # its own cached records, served
    written = sidecar.read_bytes()
    assert list(json.loads(written)["sources"]) == [_FEED] and _holds_no_trace_of(written, "token-records")


def test_a_credential_in_a_fragment_is_taken_out_and_never_cached(tmp_path, monkeypatch, caplog):
    from mnemiq.config import shown_url

    assert shown_url(f"{_FEED}#access_token=tok-fragment&state=s") == f"{_FEED}#state=s"
    assert shown_url(f"{_FEED}#access_token=tok-fragment") == _FEED
    assert shown_url(f"{_FEED}#section") == f"{_FEED}#section"   # no parameter: kept
    url = f"{_FEED}#access_token=tok-fragment"
    sidecar = tmp_path / "w.json"
    _sidecar(sidecar, {url: "w0"})   # as an earlier engine wrote it
    with caplog.at_level(logging.WARNING):
        sent, _ = _pull(monkeypatch, url, sidecar, "w1", "d1")
    assert "since=" not in sent[0] and "contains a `#`" in caplog.text and "tok-fragment" not in caplog.text
    assert _holds_no_trace_of(sidecar.read_bytes(), "tok-fragment")


def test_a_profile_record_shows_a_schemeless_url_setting_without_its_token():
    from mnemiq.profiles import resolved_view

    view = resolved_view(Settings(llm_base_url="model.example/v1?token=tok-schemeless-profile", llm_api_key="k",
                                  llm_model="vendor-model@2024-06-20"), "duckdb")["settings"]
    assert view["llm_base_url"] == "model.example/v1" and view["llm_model"] == "vendor-model@2024-06-20"


def test_the_pipeline_script_exports_the_url_given_and_never_echoes_it(tmp_path):
    import os
    import pathlib
    import subprocess

    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "slm-pipeline-env.sh"
    given = "http://chat:pw-slm-url@gpu.example:8003/v1?api_key=key-slm-url"
    run = subprocess.run(["bash", "-c", f'source "{script}" "$GIVEN" arctic && [ "$MNEMIQ_LLM_BASE_URL" = "$GIVEN" ] '
                                        '&& echo exported-as-given'],
                         env={**os.environ, "GIVEN": given, "MNEMIQ_LLM_BASE_URL": "https://hosted.example/v1",
                              "MNEMIQ_LLM_API_KEY": "hosted-key"}, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and "exported-as-given" in run.stdout
    assert "pw-slm-url" not in run.stdout + run.stderr and "key-slm-url" not in run.stdout + run.stderr


# --- the code that connects reads each value as set -------------------------------------------------------------------


def test_a_postgres_source_is_attached_with_its_dsn_as_set(monkeypatch):
    from mnemiq.adapters import resolve

    seen = {}
    monkeypatch.setattr(resolve, "DuckDBAdapter", lambda **kwargs: seen.update(kwargs) or object())
    settings = _everything().model_copy(update={"superset_mcp_url": None})   # Superset mode attaches no source
    resolve.adapter_for(settings.source_specs()[0], settings)
    assert seen["attach_target"] == WITHHELD["pg_dsn"][1] and seen["attach_type"] == "POSTGRES"


def test_the_oracle_pool_opens_with_its_passwords_as_set(monkeypatch):
    from mnemiq.adapters import resolve

    seen = {}
    monkeypatch.setattr(resolve, "OracleAdapter", lambda **kwargs: seen.update(kwargs) or object())
    settings = _everything().model_copy(update={"oracle_user": "app", "superset_mcp_url": None})
    resolve.adapter_for(SourceSpec(id="ora", kind="oracle", target="db.example.com/svc", catalog="ora",
                                   schema="APP"), settings)
    assert seen["password"] == WITHHELD["oracle_password"][1]
    assert seen["wallet_password"] == WITHHELD["oracle_wallet_password"][1]


def test_the_model_clients_are_built_with_their_urls_and_keys_as_set(monkeypatch):
    from mnemiq import runtime
    from mnemiq.llm.client import LLMClient
    from mnemiq.llm.embeddings import LLMEmbedder

    settings = _everything()
    chat = LLMClient(settings)._client
    assert chat.api_key == "key-llm-api" and chat.base_url.password == "pw-llm-url"
    embed = LLMEmbedder(settings)._client
    assert embed.api_key == "key-embed-api" and "key-embed-url" in str(embed.base_url)

    built = []
    monkeypatch.setattr(runtime, "LLMClient", lambda s: built.append((s.llm_base_url, s.llm_api_key)) or object())
    runtime._build_metric_step(settings, client=object())
    runtime._build_mode_verifiers(settings.model_copy(update={"verify_override": "1"}), client=object())
    assert built == [(WITHHELD["metric_base_url"][1], "key-metric-api"),
                     (WITHHELD["verify_base_url"][1], "key-verify-api")]


def test_the_verity_token_exchange_sends_its_secret_as_set(monkeypatch):
    from mnemiq import verity_http
    from mnemiq.enrichment import verity_auth

    sent = []

    def urlopen(request, timeout=0):
        sent.append(request)
        return _Page(json.dumps({"access_token": "t", "expires_in": 600}).encode())

    monkeypatch.setattr(verity_http, "urlopen", urlopen)
    verity_auth.reset_token_cache()
    token_url = "https://kc.example.com/realms/r/protocol/openid-connect/token?audience=verity"   # one urllib can call
    settings = _everything().model_copy(update={"verity_client_id": "mnemiq", "verity_token_url": token_url})
    assert verity_auth.access_token(settings) == "t"
    verity_auth.reset_token_cache()
    (request,) = sent
    assert request.full_url == token_url
    assert parse_qs(request.data.decode())["client_secret"] == ["secret-verity-client"]


def test_shown_url_is_without_credentials_except_where_the_password_cannot_be_placed():
    from mnemiq.config import shown_url, without_credentials

    for url in ("https://u:p@h/v1", "postgresql://r:p@h/db", "https://h/v1?api_key=k&x=1", "host=h password=p",
                "https://h/models@v2", "/data/x.duckdb"):
        assert shown_url(url) == without_credentials(url)
    assert shown_url("https://u:p?w@h/v1") == shown_url("https://u:p#w@h/v1") == "(unreadable url)"

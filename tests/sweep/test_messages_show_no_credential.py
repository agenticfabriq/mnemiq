"""What a sweep says about a deployment's URLs names each as `shown_url` shows it, a URL whose password holds a raw `?`
or `#` included, which no reading can split from its host; and its fingerprint reads the settings as set, never as they
print."""

from __future__ import annotations

import pytest

from mnemiq.config import Settings
from mnemiq.profiles import resolved_view
from mnemiq.sweep.config import _answering_settings, deployment_settings, load_config, scrub_credentials
from mnemiq.sweep.run import _credentials_in, _endpoints, _hidden, _known_secrets

from .conftest import UNREACHABLE, tiny_files, write_config

UNPLACED = "http://embed:pw-unplaced?raw@embedder.example/v1"


def _with_embedder(tmp_path, url: str):
    d = tiny_files(tmp_path)
    d.env.write_text(d.env.read_text().replace(f"MNEMIQ_EMBED_BASE_URL='{UNREACHABLE}'",
                                               f"MNEMIQ_EMBED_BASE_URL='{url}'"))
    return load_config(write_config(tmp_path, deployment=d))


def test_a_dead_endpoint_is_named_without_a_password_no_reading_places(tmp_path):
    cfg = _with_embedder(tmp_path, UNPLACED)
    named = _endpoints(cfg, "m")
    assert "the embedder at (unreadable url)" in named and "pw-unplaced" not in named


def test_a_dead_endpoint_written_with_a_leading_space_is_named_without_its_user(tmp_path):
    # A leading space read ` http` as a scheme that is not the web's, which keeps a user: a URL setting is read trimmed.
    named = _endpoints(_with_embedder(tmp_path, " http://tok-sweep@embedder.example/v1"), "m")
    assert "the embedder at http://embedder.example/v1" in named and "tok-sweep" not in named


def test_a_workers_message_hides_a_password_no_reading_places(tmp_path):
    cfg = _with_embedder(tmp_path, UNPLACED)
    said = _hidden(f"the embedder at {UNPLACED} did not answer", _known_secrets(cfg))
    assert said == "the embedder at (unreadable url) did not answer"


def test_an_engine_message_naming_a_deployment_url_hides_a_password_no_reading_places():
    settings = Settings.model_construct(embed_base_url=UNPLACED)
    assert scrub_credentials(f"embed_base_url={UNPLACED!r}", settings) == "embed_base_url='(unreadable url)'"


def test_the_fingerprint_reads_the_settings_as_set_not_as_they_print(tmp_path):
    # The settings' repr leaves out every URL and DSN; the fingerprint keeps each one, credentials taken out.
    cfg = _with_embedder(tmp_path, "http://embed:pw-fingerprint@embedder.example/v1?version=2")
    settings = deployment_settings(cfg)
    assert "embedder.example" not in repr(settings)
    view = _answering_settings(settings)
    assert view["embed_base_url"] == "http://embedder.example/v1?version=2"
    assert "pw-fingerprint" not in repr(view)


def test_a_credential_in_a_fragment_is_found_as_one_in_a_query_is():
    found = _credentials_in("https://embedder.example/v1#access_token=tok-fragment-sweep&state=s")
    assert "tok-fragment-sweep" in found and "s" not in found


# Each URL, what a sweep's fingerprint reads of it, and what a profile's version hashes of it. The base read a well-formed
# URL as `without_credentials` does, but kept its fragment, and kept a profile URL setting with no scheme as written.
@pytest.mark.parametrize("url, fingerprint_reads, version_reads", [
    ("http://10.0.0.5:8000/v1", "http://10.0.0.5:8000/v1", "http://10.0.0.5:8000/v1"),
    ("http://10.0.0.5:8000/v1?tenant=acme", "http://10.0.0.5:8000/v1?tenant=acme", "http://10.0.0.5:8000/v1?tenant=acme"),
    ("http://10.0.0.5:8000/v1#section", "http://10.0.0.5:8000/v1#section", "http://10.0.0.5:8000/v1#section"),
    ("10.0.0.5:8000/v1", "10.0.0.5:8000/v1", "10.0.0.5:8000/v1"),   # no scheme, nothing to take out: neither moves
    # Both move: a fragment parameter named like a credential (by the same name rule as a query's, so `design`, which
    # holds `sig`) is taken out, as a query's always was.
    ("http://10.0.0.5:8000/v1#design=a", "http://10.0.0.5:8000/v1", "http://10.0.0.5:8000/v1"),
    # The profile version moves and the fingerprint does not: a profile URL setting with no scheme is read as a URL
    # now, as the fingerprint always read it, so what that reading takes out (a query parameter so named, a user and
    # password, whatever comes before an @) leaves the version as well.
    ("10.0.0.5:8000/v1?token=tok-schemeless", "10.0.0.5:8000/v1", "10.0.0.5:8000/v1"),
    ("u:pw-schemeless@10.0.0.5:8000/v1", "10.0.0.5:8000/v1", "10.0.0.5:8000/v1"),
    ("10.0.0.5:8000/models/a@b/v1", "b/v1", "b/v1"),
    # Whitespace at the ends: read trimmed for the profile version, which moves where that takes something out; the
    # fingerprint reads the setting as it always did, and does not move.
    (" https://tok-space@10.0.0.5:8000/v1", " https://tok-space@10.0.0.5:8000/v1", "https://10.0.0.5:8000/v1"),
    ("http://10.0.0.5:8000/v1 ", "http://10.0.0.5:8000/v1 ", "http://10.0.0.5:8000/v1 "),   # nothing out: neither
])
def test_which_configurations_get_a_new_fingerprint_and_profile_version(url, fingerprint_reads, version_reads,
                                                                         monkeypatch):
    import os

    for name in [n for n in os.environ if n.startswith("MNEMIQ_")]:
        monkeypatch.delenv(name)
    settings = Settings(llm_base_url=url, pg_dsn="postgresql://reader@db.example/src")
    assert _answering_settings(settings)["llm_base_url"] == fingerprint_reads
    assert resolved_view(settings, "duckdb")["settings"]["llm_base_url"] == version_reads
    assert _answering_settings(settings)["pg_dsn"] == "postgresql://reader@db.example/src"   # a DSN with no password

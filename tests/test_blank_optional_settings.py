import os
import subprocess
import typing

import pytest
from pydantic import ValidationError

from mnemiq.config import Settings

# Optional settings that are not text: a blank value for one of these is no number, so it must read as unset.
OPTIONAL_NUMBERS = ("writer_temperature", "llm_seed", "llm_context_window", "pg_pool_max", "superset_database_id")


def _sourced(text: str, tmp_path) -> dict[str, str]:
    """The MNEMIQ_* variables a shell holds after `set -a; . ./.env; set +a`, which is how a copied `.env.example` is
    loaded: `NAME=  # note` sets NAME to the empty string, not to unset."""
    env_file = tmp_path / ".env"
    env_file.write_text(text)
    out = subprocess.run(
        ["bash", "-c", f"set -a; . '{env_file}'; set +a; env -0"],
        check=True, capture_output=True, env={"PATH": os.environ["PATH"]},
    ).stdout.decode()
    return dict(kv.split("=", 1) for kv in out.split("\0") if kv.startswith("MNEMIQ_"))


def test_a_sourced_env_example_starts_the_engine(monkeypatch, tmp_path):
    """`.env.example` says "Copy to .env" and renders every unset optional setting as `NAME=`. A sourced copy sets each to
    "", and an optional number that refused it stopped every boot -- one at a time, as each was added with no default.
    This loads the whole template the way a shell does, so the next one is caught here."""
    for name in [n for n in os.environ if n.startswith("MNEMIQ_")]:
        monkeypatch.delenv(name)
    env = _sourced(Settings.env_example(), tmp_path)
    assert env["MNEMIQ_WRITER_TEMPERATURE"] == ""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    settings = Settings()
    for name in OPTIONAL_NUMBERS:
        assert getattr(settings, name) is None, name
    assert settings.guard_fanout is None
    assert settings.mode_settings is None


def test_every_optional_non_text_setting_is_covered_here():
    """OPTIONAL_NUMBERS is what the test above asserts on; a new optional number must be named in it."""
    optional_numbers = {
        name for name, info in Settings.model_fields.items()
        if type(None) in typing.get_args(info.annotation)
        and {int, float} & set(typing.get_args(info.annotation))
    }
    assert optional_numbers == set(OPTIONAL_NUMBERS)


@pytest.mark.parametrize("blank", ["", "   ", "\t"])
@pytest.mark.parametrize("name", OPTIONAL_NUMBERS)
def test_a_blank_optional_number_reads_as_unset(monkeypatch, name, blank):
    monkeypatch.setenv(f"MNEMIQ_{name.upper()}", blank)
    assert getattr(Settings(), name) is None


@pytest.mark.parametrize("name", OPTIONAL_NUMBERS)
def test_a_blank_optional_number_given_directly_reads_as_unset(name):
    assert getattr(Settings(**{name: "  "}), name) is None


def test_a_set_number_still_parses(monkeypatch):
    monkeypatch.setenv("MNEMIQ_WRITER_TEMPERATURE", "0.5")
    monkeypatch.setenv("MNEMIQ_LLM_SEED", "42")
    monkeypatch.setenv("MNEMIQ_LLM_CONTEXT_WINDOW", "8192")
    settings = Settings()
    assert (settings.writer_temperature, settings.llm_seed, settings.llm_context_window) == (0.5, 42, 8192)


@pytest.mark.parametrize("name", OPTIONAL_NUMBERS)
def test_a_bad_value_is_still_refused_not_read_as_unset(monkeypatch, name):
    monkeypatch.setenv(f"MNEMIQ_{name.upper()}", "abc")
    with pytest.raises(ValidationError):
        Settings()


def test_blank_text_settings_stay_blank(monkeypatch):
    """Only a number has no blank reading: a blank text setting is the value it was given, as before."""
    monkeypatch.setenv("MNEMIQ_TENANT", "")
    assert Settings().tenant == ""

"""docs/settings.md is the reference for every setting, so it is checked against the code that defines them: each
setting has exactly one row, in the table for where it may be set, showing the code's default (or, for a per-mode
setting, each mode's own value), and each technique a row names is a section of the doc. A setting added, removed,
reclassified or given a new default fails here until the doc says so."""

import os

import pytest

from mnemiq.agent.modes import MODES
from mnemiq.config import ModeSettings, Settings
from mnemiq import settings_reference
from mnemiq.profiles import DEPLOYMENT_SETTINGS, PROFILE_SETTINGS
from mnemiq.settings_reference import NO_TECHNIQUE, reference_text, rows, section, shown, worth_trying

@pytest.fixture(scope="module")
def doc() -> str:
    return reference_text()


@pytest.fixture(scope="module")
def defaults() -> Settings:
    """What a deployment gets with nothing set: the field defaults, and the ones `Settings` fills in itself (the
    chat and embedding models, the source id and the store path)."""
    with pytest.MonkeyPatch.context() as env:
        for name in [n for n in os.environ if n.startswith("MNEMIQ_")]:
            env.delenv(name)
        return Settings()


def techniques(doc: str) -> set[str]:
    return set(settings_reference.techniques(doc))


def test_every_profile_setting_has_one_row_with_its_default_and_technique(doc, defaults):
    table = rows(section(doc, "Profile settings"))
    assert set(table) == PROFILE_SETTINGS
    named = techniques(doc)
    for name, (default, technique, _worth, _what) in table.items():
        assert default == shown(getattr(defaults, name)), name
        assert technique == NO_TECHNIQUE or technique in named, (name, technique)


def test_every_per_mode_setting_has_one_row_with_each_modes_own_value(doc):
    table = rows(section(doc, "Per-mode settings"))
    assert set(table) == set(ModeSettings.model_fields)
    assert list(MODES) == ["instant", "thinking", "deep"]
    named = techniques(doc)
    for name, (instant, thinking, deep, technique, _worth, _what) in table.items():
        assert [instant, thinking, deep] == [shown(getattr(MODES[m], name)) for m in MODES], name
        assert technique == NO_TECHNIQUE or technique in named, (name, technique)


def test_every_deployment_setting_has_one_row_with_its_default(doc, defaults):
    table = rows(section(doc, "Deployment settings"))
    assert set(table) == DEPLOYMENT_SETTINGS
    for name, (default, _what) in table.items():
        assert default == shown(getattr(defaults, name)), name


def test_no_setting_is_in_two_tables(doc):
    profile = set(rows(section(doc, "Profile settings")))
    deployment = set(rows(section(doc, "Deployment settings")))
    assert not profile & deployment


def test_every_environment_variable_that_is_not_the_name_in_capitals_is_given(doc):
    for name, field in Settings.model_fields.items():
        alias = field.validation_alias
        if isinstance(alias, str) and alias != f"MNEMIQ_{name.upper()}":
            assert f"`{name}` is `{alias}`" in doc, name


def test_every_technique_has_a_setting_that_names_it(doc):
    used = {cells[1] for cells in rows(section(doc, "Profile settings")).values()}
    used |= {cells[3] for cells in rows(section(doc, "Per-mode settings")).values()}
    assert techniques(doc) <= used


def test_every_setting_says_which_values_are_worth_trying(doc):
    """The column after Technique: values a first sweep should try, or `-` for a setting the guide explains without
    offering (a plain parameter always)."""
    for heading, technique_at in (("Profile settings", 1), ("Per-mode settings", 3)):
        for name, cells in rows(section(doc, heading)).items():
            offered = worth_trying(cells[technique_at + 1])
            assert offered is None or offered, (name, cells[technique_at + 1])
            if cells[technique_at] == NO_TECHNIQUE:
                assert offered is None, name

"""The settings reference (docs/settings.md) ships inside the engine, so an installed engine, which has no docs folder,
reads the same text a checkout does, through one module: the doc's own test and the sweep guide both read it there."""

import tomllib
from pathlib import Path

import pytest

from mnemiq import settings_reference
from mnemiq.settings_reference import reference_text, rows, section, techniques, worth_trying


def test_techniques_are_the_reference_sections_in_order():
    names = list(techniques(reference_text()))
    assert names[:4] == ["Schema form", "Schema retrieval", "Approved corrections", "Reasoning before the SQL"]
    assert names[-1] == "The answer's form" and len(names) == 15


def test_a_techniques_prose_runs_to_the_next_heading():
    prose = techniques("## Techniques\n\n### One\n\nFirst.\n\n### Two\n\nSecond.\n\n## After\n\nNot it.\n")
    assert prose == {"One": "First.", "Two": "Second."}


def test_the_reference_is_found_without_a_checkout(tmp_path, monkeypatch):
    packaged = tmp_path / "_reference" / "settings.md"
    packaged.parent.mkdir()
    packaged.write_text("X")
    monkeypatch.setattr(settings_reference, "_packaged", lambda: packaged)
    assert reference_text() == "X"   # the packaged copy wins over the checkout's docs/settings.md


def test_with_neither_copy_the_error_names_both_places(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_reference, "_packaged", lambda: tmp_path / "packaged.md")
    monkeypatch.setattr(settings_reference, "_checkout", lambda: tmp_path / "checkout.md")
    with pytest.raises(FileNotFoundError) as caught:
        reference_text()
    assert "packaged.md" in str(caught.value) and "checkout.md" in str(caught.value)


def test_a_missing_section_and_a_setting_twice_are_refused_without_asserts():
    with pytest.raises(ValueError, match="no '## Nowhere' section"):
        section("## Here\n", "Nowhere")
    with pytest.raises(ValueError, match="retrieval_k has two rows"):
        rows("| `retrieval_k` | `24` |\n| `retrieval_k` | `36` |\n")


def test_values_worth_trying_are_the_cells_literals_or_none():
    assert worth_trying("-") is None
    assert worth_trying("`16`, `36`") == ["16", "36"]
    assert worth_trying('`"ddl"`, `"bare"`') == ['"ddl"', '"bare"']
    with pytest.raises(ValueError, match="worth trying"):
        worth_trying("16, 36")   # a literal is always in backticks


def test_the_wheel_puts_the_reference_where_the_module_reads_it():
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    mapping = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert mapping == {"docs/settings.md": "mnemiq/_reference/settings.md"}
    assert Path(str(settings_reference._packaged())).parts[-3:] == ("mnemiq", "_reference", "settings.md")
    assert settings_reference._checkout().parts[-2:] == ("docs", "settings.md")

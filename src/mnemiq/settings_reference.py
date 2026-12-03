"""The settings reference, docs/settings.md, read the one way everything reads it.

The doc is the reference for every setting a deployment, a profile or a mode can change, and its test holds it to the
code that defines them. The sweep guide renders from it, so the guide says exactly what the reference says. An
installed engine has no docs folder, so the wheel carries the doc inside the package (`mnemiq/_reference/settings.md`,
pyproject's `force-include`); a checkout reads `docs/settings.md` itself.
"""

from __future__ import annotations

import re
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

# A table row whose first cell is a setting's name in backticks, and the rest of its cells.
ROW = re.compile(r"^\|\s*`([a-z_]+)`\s*\|(.*)\|\s*$")
# The Technique cell of a setting no technique section describes.
NO_TECHNIQUE = "plain parameter"


def _packaged() -> Traversable:
    return resources.files("mnemiq") / "_reference" / "settings.md"


def _checkout() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "settings.md"


def reference_text() -> str:
    """The reference's text: the copy the wheel ships when there is one, else the checkout's own."""
    packaged, checkout = _packaged(), _checkout()
    for place in (packaged, checkout):
        if place.is_file():
            return place.read_text(encoding="utf-8")
    raise FileNotFoundError(f"the settings reference is in neither {packaged} (an installed engine) nor {checkout} "
                            "(a checkout)")


def shown(value) -> str:
    """A value as the doc writes it: as a profile file (TOML) spells it, or `unset`."""
    if value is None:
        return "unset"
    if isinstance(value, bool):
        return "`true`" if value else "`false`"
    if isinstance(value, (int, float)):
        return f"`{value}`"
    return f'`"{value}"`'


def section(text: str, heading: str) -> str:
    """The text under a `## ` heading, up to the next one."""
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not match:
        raise ValueError(f"docs/settings.md has no '## {heading}' section")
    return match.group(1)


def rows(text: str) -> dict[str, list[str]]:
    """Each table row whose first cell is a setting, as its name and its other cells; a name twice is refused."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        match = ROW.match(line)
        if match:
            name = match.group(1)
            if name in found:
                raise ValueError(f"{name} has two rows")
            found[name] = [cell.strip() for cell in match.group(2).split("|")]
    return found


def techniques(text: str) -> dict[str, str]:
    """Each `### ` technique under `## Techniques`, in the doc's order, to its prose up to the next heading."""
    parts = re.split(r"^### (.+)$", section(text, "Techniques"), flags=re.M)
    return {name: prose.strip() for name, prose in zip(parts[1::2], parts[2::2])}


_LITERALS = re.compile(r"`[^`]+`(?:, `[^`]+`)*")


def worth_trying(cell: str) -> list[str] | None:
    """A Worth trying cell's values, each a TOML literal as a sweep config spells it; None for `-`, a setting the guide
    explains without offering."""
    if cell == "-":
        return None
    if not _LITERALS.fullmatch(cell):
        raise ValueError(f"{cell!r} is not a list of values worth trying, each in backticks, or -")
    return re.findall(r"`([^`]+)`", cell)

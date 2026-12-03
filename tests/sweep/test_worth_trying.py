"""The values the settings reference suggests trying, and each number setting's limits, as a sweep config reads them.

The sweep guide offers the reference's suggested values as ticks and a box for any other number within the limits the
engine declares, so each suggestion must load in a `[space]` (a per-mode one in `[space.instant]`, the mode the test
config runs), and the limits must sit where the engine's fields put them: an inclusive bound (`ge`, `le`) loads at the
bound and fails just past it, an exclusive one (`gt`, `lt`) fails at the bound and loads just inside it, and a value of
the wrong type fails everywhere. A sweep config cannot spell unset (TOML has no null), so unset is never offered there.
"""

import tomllib
import types
import typing

import pytest
from annotated_types import Ge, Gt, Le, Lt

from mnemiq.config import ModeSettings, Settings
from mnemiq.settings_reference import reference_text, rows, section, worth_trying
from mnemiq.sweep.config import ENDPOINT_FACTS, SweepConfigError, load_config

from .conftest import write_config

DOC = reference_text()
PROFILE = rows(section(DOC, "Profile settings"))     # cells: default, technique, worth trying, what it does
PER_MODE = rows(section(DOC, "Per-mode settings"))   # cells: instant, thinking, deep, technique, worth trying, what


def _field(scope: str, name: str):
    return (Settings if scope == "profile" else ModeSettings).model_fields[name]


def _base(annotation):
    """The type a sweep can spell: the annotation without its None."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        (only,) = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return only
    return annotation


def _settings():
    """Each (scope, name) of the two tables a [space] may vary: an endpoint fact belongs to [models] instead."""
    yield from (("profile", name) for name in PROFILE if name not in ENDPOINT_FACTS)
    yield from (("mode", name) for name in PER_MODE)


OFFERED = [(scope, name, literal) for scope, name in _settings()
           for literal in worth_trying((PROFILE[name][2] if scope == "profile" else PER_MODE[name][4])) or []]
NUMBERS = [(scope, name) for scope, name in _settings() if _base(_field(scope, name).annotation) in (int, float)]
CHOICES = [(scope, name) for scope, name in _settings()
           if _base(_field(scope, name).annotation) is bool
           or typing.get_origin(_base(_field(scope, name).annotation)) is typing.Literal]


def _loads(where, scope: str, name: str, value) -> bool:
    where.mkdir()
    space = {name: [value]} if scope == "profile" else {"instant": {name: [value]}}
    try:
        load_config(write_config(where, space=space))
    except SweepConfigError:
        return False
    return True


@pytest.mark.parametrize("scope, name, literal", OFFERED, ids=[f"{s}-{n}-{v}" for s, n, v in OFFERED])
def test_each_value_worth_trying_loads_in_a_sweep_space(tmp_path, scope, name, literal):
    assert _loads(tmp_path / "c", scope, name, tomllib.loads(f"v = {literal}")["v"])


def test_the_reference_offers_values_for_numbers_and_choices_alike():
    assert {"retrieval_k", "candidates", "verify_threshold"} <= {name for _, name, _ in OFFERED}
    assert {"corrector", "short_vote", "writer_reasoning"} <= {name for _, name, _ in OFFERED}


@pytest.mark.parametrize("scope, name", NUMBERS, ids=[f"{s}-{n}" for s, n in NUMBERS])
def test_a_number_settings_bounds_hold_where_the_engine_declares_them(tmp_path, scope, name):
    field = _field(scope, name)
    kind = _base(field.annotation)
    step = 1 if kind is int else 0.01
    checks: list[tuple[object, bool]] = [("seven", False)]
    for limit in field.metadata:
        if isinstance(limit, Ge):
            checks += [(kind(limit.ge), True), (kind(limit.ge - step), False)]
        elif isinstance(limit, Gt):
            checks += [(kind(limit.gt), False), (kind(limit.gt + step), True)]
        elif isinstance(limit, Le):
            checks += [(kind(limit.le), True), (kind(limit.le + step), False)]
        elif isinstance(limit, Lt):
            checks += [(kind(limit.lt), False), (kind(limit.lt - step), True)]
    if len(checks) == 1:   # no bound: the type alone is checked
        checks.append((kind(7), True))
    for at, (value, loads) in enumerate(checks):
        assert _loads(tmp_path / str(at), scope, name, value) is loads, (value, loads)


@pytest.mark.parametrize("scope, name", CHOICES, ids=[f"{s}-{n}" for s, n in CHOICES])
def test_a_choice_settings_values_load_and_one_outside_fails(tmp_path, scope, name):
    kind = _base(_field(scope, name).annotation)
    allowed = [True, False] if kind is bool else list(typing.get_args(kind))
    for at, value in enumerate(allowed):
        assert _loads(tmp_path / str(at), scope, name, value), value
    assert not _loads(tmp_path / "outside", scope, name, "none of these")


def test_the_limits_cover_an_exclusive_bound_and_a_setting_with_none():
    assert ("mode", "budget_s") in NUMBERS and any(isinstance(m, Gt) for m in _field("mode", "budget_s").metadata)
    assert ("profile", "llm_seed") in NUMBERS and not _field("profile", "llm_seed").metadata

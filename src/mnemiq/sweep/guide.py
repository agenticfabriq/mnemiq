"""The sweep guide's data: what `mnemiq sweep guide` renders as a page that teaches the engine's settings.

Everything here is read, never worked out. The settings, their techniques and the values worth trying come from the
settings reference (`mnemiq.settings_reference`), each setting's type and limits from the field that defines it, the
starters' results from the evidence each ships with, and a sweep's from its own records through the report's code
(`report`, `kept_values`, `printed_p`, `report_repeats`), with controls off: a control opens its source and runs SQL,
which the guide never does. A page built with no starters and no sweep holds no measured number at all.
"""

from __future__ import annotations

import tomllib
import types
import typing
from dataclasses import asdict, dataclass
from datetime import date
import re
from pathlib import Path

import mnemiq
from mnemiq.agent.modes import MODES
from mnemiq.config import ModeSettings, Settings
from mnemiq.profiles import PROFILE_SETTINGS, flattened_entry, starter_names, starter_path
from mnemiq.settings_reference import (
    NO_TECHNIQUE, reference_text, rows, section, shown, techniques, worth_trying,
)
from mnemiq.sweep.config import SweepConfig, start_profile, start_starter, sweep_record
from mnemiq.sweep.report import kept_values, printed_p, report, report_repeats
from mnemiq.sweep.run import engine_build
from mnemiq.sweep.screen_evidence import read_screen_evidence, screen_builds
from mnemiq.sweep.starters import Counts, read_evidence

# The start a sweep with no [start] runs from.
DEFAULTS = "defaults"
# What the page says when no count of runs is decided yet. The guide's own words, never the engine's message, which
# can name a profile file or a reason a shared page should not carry.
ONE_RUN_NOTE = ("No count of runs is decided yet, so each arm is read at one run, as mnemiq sweep report reads it "
                "until one is.")
# A run's counts the page shows, as the report and the evidence name them.
_COUNTED = ("valid", "cases", "right", "wrong", "declined", "made_up")


@dataclass(frozen=True)
class Setting:
    """One setting as the guide explains and offers it.

    `defaults` is the reference's own cell for each place the setting has a value (`profile`, or each mode).
    `literals` are the values worth trying, each a TOML literal as a sweep config spells it. `equals_start` maps each
    start (`defaults`, or a shipped starter by name) and each place (`profile`, or a mode) to the literals equal to
    that start's value there: ticking one adds no arm."""

    name: str
    scope: str                 # "profile" or "mode": where a sweep's [space] varies it
    technique: str
    what: str
    defaults: dict[str, str]
    kind: str                  # "bool", "choice", "int", "float" or "text"
    choices: list              # the values a bool or choice setting takes
    bounds: dict[str, float]   # the engine's limits: keys among ge, gt, le, lt
    literals: list[str]
    offered: bool
    equals_start: dict[str, dict[str, list[str]]]


def _base(annotation):
    """The type a sweep can spell: the annotation without its None."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        (only,) = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        return only
    return annotation


def _kind(annotation) -> tuple[str, list]:
    base = _base(annotation)
    if base is bool:
        return "bool", [True, False]
    if typing.get_origin(base) is typing.Literal:
        return "choice", list(typing.get_args(base))
    if base is int:
        return "int", []
    if base is float:
        return "float", []
    return "text", []


def _bounds(metadata) -> dict[str, float]:
    """The limits a field declares (`Field(ge=1)` and the like), read by name: each limit pydantic records carries its
    own, and the guide imports no library of pydantic's to tell them apart."""
    found: dict[str, float] = {}
    for limit in metadata:
        for name in ("ge", "gt", "le", "lt"):
            if (value := getattr(limit, name, None)) is not None:
                found[name] = value
    return found


def _same(a, b) -> bool:
    """Equal as a setting's values: `true` is not `1`."""
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _value(literal: str):
    return tomllib.loads(f"v = {literal}")["v"]


def _start_values(names: list[str], folder: Path | None) -> dict[str, dict[str, dict[str, object]]]:
    """Each start's value of every profile setting (`profile`) and every mode setting in each mode: the engine's
    defaults, and each starter's file as its layers set it (no deployment and no key needed), the rest defaulted."""
    profile_defaults = {name: field.get_default(call_default_factory=True)
                        for name, field in Settings.model_fields.items()}
    starts = {DEFAULTS: {"profile": profile_defaults,
                         **{mode: {name: getattr(MODES[mode], name) for name in ModeSettings.model_fields}
                            for mode in MODES}}}
    for name in names:
        entry = flattened_entry(starter_path(name, folder), name)
        values = {"profile": {setting: getattr(entry, setting) if setting in entry.model_fields_set else default
                              for setting, default in profile_defaults.items()}}
        for mode in MODES:
            own = getattr(entry, mode, None)
            values[mode] = {setting: getattr(own, setting) if own is not None and setting in own.model_fields_set
                            else default for setting, default in starts[DEFAULTS][mode].items()}
        starts[name] = values
    return starts


def settings(text: str, starters: list[str], folder: Path | None = None) -> list[Setting]:
    """Every profile and per-mode setting the reference explains, in its order, a setting in both tables
    (`card_style`) once, as the profile setting it is."""
    profile = rows(section(text, "Profile settings"))    # default, technique, worth trying, what it does
    per_mode = rows(section(text, "Per-mode settings"))  # instant, thinking, deep, technique, worth trying, what
    starts = _start_values(starters, folder)
    found = []
    for name, cells in [*profile.items(), *((n, c) for n, c in per_mode.items() if n not in profile)]:
        if name in profile:
            default, technique, worth, what = cells
            defaults = {"profile": default, **(dict(zip(MODES, per_mode[name][:3])) if name in per_mode else {})}
            scope, field, places = "profile", Settings.model_fields[name], ["profile"]
        else:
            *mode_values, technique, worth, what = cells
            defaults = dict(zip(MODES, mode_values))
            scope, field, places = "mode", ModeSettings.model_fields[name], list(MODES)
        kind, choices = _kind(field.annotation)
        literals = worth_trying(worth) or []
        equals = {start: {place: [lit for lit in literals if _same(_value(lit), values[place][name])]
                          for place in places}
                  for start, values in starts.items()}
        found.append(Setting(name=name, scope=scope, technique=technique, what=what, defaults=defaults, kind=kind,
                             choices=choices, bounds=_bounds(field.metadata), literals=literals,
                             offered=bool(literals) and technique != NO_TECHNIQUE, equals_start=equals))
    return found


def _counts(counts: Counts, made_up: bool) -> dict:
    shown_ = {key: getattr(counts, key) for key in _COUNTED if key != "made_up"}
    return shown_ | ({"made_up": counts.made_up} if made_up else {})


def starter_results(folder: Path | None = None) -> list[dict]:
    """Each shipped starter: what it was measured on and by which rule, what it changes from the defaults, and its
    check results (the starter's settings together against the defaults) per measured mode and run. A made-up count
    is shown only where the evidence measured one, and a mode it did not measure has no result."""
    names = starter_names(folder)
    starts = _start_values(names, folder)
    found = []
    for name in names:
        evidence = read_evidence(name, folder)
        changes = {place: {setting: shown(value) for setting, value in values.items()
                           if not _same(value, starts[DEFAULTS][place][setting])}
                   for place, values in starts[name].items()}
        check = None if evidence.check is None else {
            mode: [{"run": run.run, "start": _counts(run.start, evidence.made_up_measured),
                    "defaults": _counts(run.defaults, evidence.made_up_measured)} for run in runs]
            for mode, runs in evidence.check.items() if mode in evidence.modes_measured}
        found.append({
            "name": name, "published": evidence.published, "safe_by": evidence.safe_by,
            "model_build": evidence.model_build.model_dump(), "dataset": evidence.dataset.model_dump(),
            "rule": evidence.rule.model_dump(), "modes_measured": list(evidence.modes_measured),
            "unmeasured_modes": dict(evidence.unmeasured_modes), "held_unset": list(evidence.held_unset),
            "made_up_measured": evidence.made_up_measured, "changes": changes, "check": check,
        })
    return found


def public_model_id(model: str) -> str:
    """A model's id as a page that may be sent on shows it: its last part. An id can be the path a server loaded its
    weights from, relative or not, and a repository's owner is no part of what the build is called."""
    return re.split(r"[\\/]", model.rstrip("/\\"))[-1] or model


def start_description(cfg: SweepConfig, model: str) -> str:
    """What `model` starts from, in words a shared page may carry: a starter or a profile by name, never its file."""
    path, name = start_profile(cfg, model)
    if path is None:
        return "the engine's defaults"
    if name == start_starter(cfg, model) and Path(path).name == f"{name}.toml":
        return f"the starter {name}"
    return f"the profile {name}"


def _run(run: dict, pair: dict | None = None) -> dict:
    """A run's counts, and the pair against the start's same run with the p the report prints, or None unpaired."""
    shown_pair = None if pair is None else {"only": pair["only"], "other": pair["other"],
                                            "p": printed_p(pair, one_sided=True)}
    return {"run": run["run"], **{key: run[key] for key in _COUNTED}, "pair": shown_pair}


def screen_results(records: list[dict], kept: dict[tuple[str, str], dict[str, list]]) -> list[dict]:
    """The screen's records, per model and mode in the order they come: the start's runs, and each arm that changes
    one setting and is valid in every run, with each run's counts and its pair against the start's same run (the p as
    the report prints it, one-sided, the screen's), and whether the screen kept it."""
    groups: dict[tuple[str, str], dict] = {}
    for record in records:
        if record["control"] is not None or (record["round"] != "screen" and record["arm"] != "start"):
            continue
        key = (record["model"], record["mode"])
        group = groups.setdefault(key, {"model": key[0], "mode": key[1], "start": None, "arms": []})
        if record["arm"] == "start":
            group["start"] = {"valid": record["valid"], "runs": [_run(run) for run in record["runs"]]}
            continue
        if not record["valid"] or len(record["changes"]) != 1:
            continue
        ((changed, value),) = record["changes"].items()
        pairs = {pair["run"]: pair for pair in record["pairs"]}
        group["arms"].append({
            "setting": changed.rpartition(".")[2],   # a mode setting's change is named with its mode
            "value": value, "shown": shown(value), "label": record["label"],
            "runs": [_run(run, pairs.get(run["run"])) for run in record["runs"]],
            # the screen's kept values are keyed by the change's own name, the mode's included
            "kept": any(_same(value, each) for each in kept.get(key, {}).get(changed, [])),
        })
    return list(groups.values())


def sweep_results(cfg: SweepConfig, dataset: str | None) -> dict:
    """A sweep's screen, read as `mnemiq sweep report` reads it: at the runs it reads each arm at, with its note when
    no count is decided yet, controls off. Names the sweep, its models by id and its questions by `dataset`, never an
    endpoint, a path or a key."""
    repeats, note = report_repeats(cfg)
    _, records = report(cfg, "screen", repeats=repeats, controls=False)
    return {
        "name": cfg.sweep.name, "dataset": dataset, "repeats": repeats, "note": None if note is None else ONE_RUN_NOTE,
        "strategy": cfg.search.strategy, "starts": {name: start_description(cfg, name) for name in cfg.models},
        "partial": not sweep_record(cfg).get("finished"),
        "models": {name: public_model_id(entry.llm_model) for name, entry in cfg.models.items()},
        "groups": screen_results(records, kept_values(cfg, records)),
    }


def _today_literal(cell: str) -> str:
    """A default as the reference's table writes it (`` `24` ``, `unset`), as a TOML literal or `unset`."""
    return cell.strip("`")


def screen_evidence_results(folder: Path | None = None) -> list[dict]:
    """Each build's published screen (`<build>.screen.json` in the starters folder, or in `folder`), in the shape
    `screen_results` gives a sweep's screen: per mode, the start's runs and each arm that changes one setting this engine
    defines and is valid in every run, each run with its pair and the p as the report prints it, with the start's value
    of the arm's setting then (`then`) and the values the engine refused there. Arms for a setting this engine no longer
    defines are counted (`lost`), never shown as another setting's. The conditions say whether the screen ran on this
    engine, by source hash."""
    known = set(PROFILE_SETTINGS) | set(ModeSettings.model_fields)
    running = engine_build()["source_sha"]
    found = []
    for build in screen_builds(folder):
        evidence = read_screen_evidence(build, folder)
        groups, lost = [], 0
        for mode, measured in evidence.measured.items():
            arms = []
            for arm in measured.arms:
                setting = arm.change.rpartition(".")[2]
                if setting not in known:
                    lost += 1
                    continue
                if not arm.valid:
                    continue
                pairs = {pair.run: pair.model_dump() for pair in arm.pairs}
                value = _value(arm.value)
                arms.append({
                    "setting": setting, "change": arm.change, "value": value, "shown": shown(value),
                    "label": f"{arm.change}={arm.value}", "kept": arm.kept,
                    "then": measured.start_values.get(arm.change),
                    "runs": [{"run": run.run, **{key: getattr(run, key) for key in _COUNTED},
                              "pair": None if run.run not in pairs else {
                                  "only": pairs[run.run]["only"], "other": pairs[run.run]["other"],
                                  "p": printed_p(pairs[run.run], one_sided=True)}}
                             for run in arm.runs],
                })
            groups.append({
                "model": evidence.build, "mode": mode,
                "start": {"valid": all(run.valid for run in measured.start),
                          "runs": [{"run": run.run, **{key: getattr(run, key) for key in _COUNTED}, "pair": None}
                                   for run in measured.start]},
                "arms": arms,
                "refused": [{"setting": each.change.rpartition(".")[2], "change": each.change, "value": each.value}
                            for each in measured.refused if each.change.rpartition(".")[2] in known],
            })
        found.append({
            "build": evidence.build,
            "conditions": {"dataset": evidence.dataset.name, "tuning": evidence.tuning.cases,
                           "repeats": evidence.rule.repeats, "engine": evidence.engine_build.version,
                           "same_engine": evidence.engine_build.source_sha == running,
                           "model": evidence.model_build.model, "published": evidence.published,
                           "made_up_measured": evidence.made_up_measured},
            "unmeasured": dict(evidence.unmeasured_modes), "groups": groups, "lost": lost,
        })
    return found


def guide_data(cfg: SweepConfig | None = None, dataset: str | None = None, folder: Path | None = None) -> dict:
    """Everything the page shows: the engine's version, the reference's techniques and settings, the starts a sweep
    can begin from, the shipped starters' results, and a sweep's when one is given."""
    text = reference_text()
    names = starter_names(folder)
    return {
        "engine": mnemiq.__version__, "generated": date.today().isoformat(), "modes": list(MODES),
        "techniques": techniques(text),
        "settings": [asdict(setting) for setting in settings(text, names, folder)],
        "starts": [DEFAULTS, *names],
        "starters": starter_results(folder),
        "sweep": sweep_results(cfg, dataset) if cfg is not None else None,
        "screens": screen_evidence_results(folder),
    }

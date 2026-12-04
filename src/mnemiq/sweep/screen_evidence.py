"""Screen evidence: a search's first round, published with the engine so the sweep guide shows each setting's effect.

A search from the engine's defaults tries each value it was given alone, against those defaults, in its screen round.
`mnemiq sweep publish-screen` writes what that round measured into `<build>.screen.json` in the starters folder, one
file per model build: per mode, the start's runs, and for each value its runs' counts, its pair against the start's
same run, whether it was valid in every run and whether the screen kept it, with the conditions they were measured
under (the build, the questions, the engine, the rule). It is written by the command, never by hand, so no number in
it is typed by a person, and it holds no endpoint, path, key or question. It is not a starter: no profile is loaded
from it.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import tempfile
import tomllib
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, ValidationError, model_validator

from mnemiq import profiles
from mnemiq.observability.answer_log import engine_commit
from mnemiq.profiles import _NAME, EVIDENCE_SUFFIX, SCREEN_SUFFIX
from mnemiq.sweep.arms import _toml, baselines, screen_arms, start_settings
from mnemiq.sweep.config import (
    SWEEP, SweepConfig, SweepConfigError, fingerprint, load_questions, start_profile, sweep_record,
)
from mnemiq.sweep.report import _arm_folders, _owed, _runs, kept_values, report, report_repeats
from mnemiq.sweep.run import OUT_LOCK, _sole, engine_build
from mnemiq.sweep.split import saved_split, split
from mnemiq.sweep.starters import (
    DATASET_LABEL_MAX, DATASET_LABEL_PATTERN, PUBLISH_LOCK, Counts, DatasetRecord, Day, DeploymentKey,
    EngineBuildRecord, ModelBuildRecord, PartCounts, _build_of, _by_deployment, _clear_stale_copies, _engine,
    _move_in, _numbered, _publishable_build, _reasons, _Record, _whole_build, build_name,
)

# The modes a screen measures: deep runs five candidates a question and is not screened.
ScreenedMode = Literal["instant", "thinking"]
Unmeasured = Literal["no_room", "start_refused"]
BuildName = Annotated[str, Field(pattern="^" + _NAME.pattern + "$")]
# A change by its own name, as an arm makes it: a profile setting bare, a mode's own setting after its mode, so the
# profile's `card_style` and instant's own `card_style` are two changes, each with its own start value.
ChangeName = Annotated[str, Field(pattern=r"^(?:(?:instant|thinking)\.)?[a-z_]+$")]


def _literal(value: str) -> str:
    """A value as a sweep config spells it: one TOML scalar."""
    try:
        parsed = tomllib.loads(f"v = {value}")["v"]
    except tomllib.TOMLDecodeError:
        raise ValueError("is not a TOML literal") from None
    if not isinstance(parsed, (bool, int, float, str)):
        raise ValueError("is not a TOML scalar")
    return value


TomlLiteral = Annotated[str, Field(max_length=64), AfterValidator(_literal)]


class ScreenRule(_Record):
    """What decided "kept": a one-sided p below `screen_alpha` in every run, and no more wrong or made-up answers than
    the bounds allow, which are 0, as a starter's are. `repeats` is the runs each arm was read at."""

    screen_alpha: float
    max_more_wrong: Literal[0]
    max_more_made_up: Literal[0]
    max_errors: int
    repeats: int


class ScreenRun(Counts):
    run: int


class ScreenPair(_Record):
    """An arm's run against the start's same run: questions right only with the arm (`only`), right only with the start
    (`other`), and the answers beyond the start's that the bounds are read against."""

    run: int
    only: int
    other: int
    more_wrong: int
    more_made_up: int


class ScreenArm(_Record):
    change: ChangeName
    value: TomlLiteral
    valid: bool
    runs: list[ScreenRun]
    pairs: list[ScreenPair]
    kept: bool


class RefusedArm(_Record):
    """A value the engine refused in this mode, before anything ran: no numbers, and not the engine's message."""

    change: ChangeName
    value: TomlLiteral


class ScreenMode(_Record):
    start: list[ScreenRun]
    # Each screened setting's value at the start, the engine's default then: a TOML literal, or `unset`, as the settings
    # reference writes a setting that holds no value (TOML cannot spell one).
    start_values: dict[ChangeName, TomlLiteral | Literal["unset"]]
    arms: list[ScreenArm]
    refused: list[RefusedArm]


class ScreenEvidence(_Record):
    """A search's screen, as `publish-screen` writes it."""

    build: BuildName
    published: Day
    fingerprint: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]   # the search's config, as `sweep.json` records it
    dataset: DatasetRecord
    tuning: PartCounts
    made_up_measured: bool   # whether the tuning part holds a question with no answer, which a made-up answer needs
    model_build: ModelBuildRecord
    engine_build: EngineBuildRecord
    rule: ScreenRule
    start: Literal["defaults"]
    modes_measured: list[ScreenedMode]
    unmeasured_modes: dict[ScreenedMode, Unmeasured]
    measured: dict[ScreenedMode, ScreenMode]
    versions: dict[ScreenedMode, dict[DeploymentKey, str]]

    @model_validator(mode="after")
    def _modes_agree(self) -> ScreenEvidence:
        if sorted(self.modes_measured) != sorted(self.measured) or len(set(self.modes_measured)) != len(
                self.modes_measured):
            raise ValueError("modes_measured must name each measured mode once")
        if both := set(self.measured) & set(self.unmeasured_modes):
            raise ValueError(f"{', '.join(sorted(both))} is both measured and unmeasured")
        if not self.measured:
            raise ValueError("no mode is measured, so the file would carry no number")
        if set(self.versions) != set(self.measured):
            raise ValueError("versions must name each measured mode")
        return self


def _folder(folder: Path | None) -> Path:
    try:
        return (profiles.starters_folder() if folder is None else Path(folder)).resolve()
    except profiles.ProfileFileError as exc:
        raise SweepConfigError(str(exc)) from None


def screen_evidence_path(build: str, folder: Path | None = None) -> Path:
    """Where the screen evidence of `build` ships: in the starters folder (or in `folder`)."""
    return _folder(folder) / f"{build}{SCREEN_SUFFIX}"


def screen_builds(folder: Path | None = None) -> list[str]:
    """The builds whose screen evidence the starters folder (or `folder`) holds: each regular file there, never a link,
    named `<build>.screen.json`."""
    home = _folder(folder)
    if not home.is_dir():
        return []
    return sorted(path.name[: -len(SCREEN_SUFFIX)] for path in home.glob(f"*{SCREEN_SUFFIX}")
                  if not path.is_symlink() and path.is_file() and path.resolve().parent == home)


def read_screen_evidence(build: str, folder: Path | None = None) -> ScreenEvidence:
    """The screen evidence of `build`, refused unless it is a regular file in the starters folder that the schema
    accepts and that names this build. A refusal says where and why, never the file's input."""
    path = screen_evidence_path(build, folder)
    if not path.exists() and not path.is_symlink():
        reason = f"{path.name} is missing"
    elif path.is_symlink() or not path.is_file() or path.resolve().parent != _folder(folder):
        reason = f"{path.name} is not a regular file in the starters folder"
    else:
        try:
            evidence = ScreenEvidence.model_validate_json(path.read_bytes())
        except OSError as exc:
            reason = f"{path.name} cannot be read: {exc.strerror}"
        except ValidationError as exc:
            reason = _reasons(exc)
        else:
            if evidence.build == build:
                return evidence
            reason = f"it names build {evidence.build!r}"
    raise SweepConfigError(f"the screen evidence of {build!r} is not valid ({reason})")


def _start_text(value: object) -> str:
    return "unset" if value is None else _toml(value)


def _no_room(state: dict, model: str, mode: str) -> bool:
    room = ((state.get("room") or {}).get(model) or {}).get(mode)
    return isinstance(room, dict) and room.get("stopped") == "no room"


def _run(run: dict) -> ScreenRun:
    return ScreenRun(**{field: run[field] for field in ScreenRun.model_fields})


def _start_versions(cfg: SweepConfig, model: str, mode: str) -> str | dict[str, str]:
    """The version the start's first run was stamped with: one, or one per deployment the sweep read."""
    folder = next((found for profile_id, _, found in _arm_folders(cfg, model, "screen", mode) if profile_id == "start"),
                  None)
    rows = _runs(folder, mode, 1).get(1) if folder is not None else None
    owed = _owed(cfg, "screen")
    found: dict[str | None, set] = {}
    for row in rows.rows if rows is not None else []:
        found.setdefault(owed.get(row.get("id")), set()).add(row.get("profile_version"))
    if not found or any(len(versions) != 1 or None in versions for versions in found.values()):
        raise SweepConfigError(f"the start's first run in {mode} does not hold one version for each deployment, so "
                               "its version cannot be published")
    one = {db_id: next(iter(versions)) for db_id, versions in found.items()}
    return one[None] if cfg.dataset.deployments is None else one


def screen_record(cfg: SweepConfig, model: str, dataset: str, *, state: dict, records: list[dict],
                  refused: dict[str, list[tuple[str, object]]], modes: list[str] | None = None) -> ScreenEvidence:
    """The screen evidence of `model` from the screen's `records` (the report's, controls off) and the sweep's record
    `state`. `refused` maps a mode to each (change name, value) the engine refused there before anything ran; `modes`
    are the modes to publish, the sweep's by default. A mode stopped for want of room, or with no start record (the
    engine refused its start), is unmeasured; a file with no measured mode is refused."""
    kept = kept_values(cfg, records)
    starts = start_settings(cfg, model)
    parts = saved_split(cfg) or split(cfg, load_questions(cfg))
    tuning, cases = parts["tuning"], load_questions(cfg)
    repeats = max((len(r["runs"]) for r in records if r["model"] == model), default=1)
    measured: dict[str, ScreenMode] = {}
    unmeasured: dict[str, str] = {}
    versions: dict[str, dict[str, str]] = {}
    numbered = _numbered(cfg)
    for mode in modes or list(cfg.modes):
        mine = [r for r in records if r["model"] == model and r["mode"] == mode and r["control"] is None]
        start = next((r for r in mine if r["arm"] == "start"), None)
        if _no_room(state, model, mode):
            unmeasured[mode] = "no_room"
            continue
        if start is None:
            unmeasured[mode] = "start_refused"
            continue
        arms, screened = [], set()
        for record in mine:
            if record["arm"] == "start" or len(record["changes"]) != 1:
                continue
            ((changed, value),) = record["changes"].items()
            screened.add(changed)
            arms.append(ScreenArm(
                change=changed, value=_toml(value), valid=record["valid"], runs=[_run(run) for run in record["runs"]],
                pairs=[ScreenPair(**{field: pair[field] for field in ScreenPair.model_fields})
                       for pair in sorted(record["pairs"], key=lambda pair: pair["run"])],
                kept=any(each == value and isinstance(each, bool) == isinstance(value, bool)
                         for each in kept.get((model, mode), {}).get(changed, []))))
        refused_here = []
        for changed, value in refused.get(mode, []):
            screened.add(changed)
            refused_here.append(RefusedArm(change=changed, value=_toml(value)))
        measured[mode] = ScreenMode(
            start=[_run(run) for run in start["runs"]],
            start_values={changed: _start_text(starts.get(changed)) for changed in sorted(screened)},
            arms=arms, refused=refused_here)
        versions[mode] = _by_deployment(_start_versions(cfg, model, mode), numbered)
    if not measured:
        raise SweepConfigError(f"no mode of {model!r} has a screen to publish: "
                               + ", ".join(f"{mode} ({why})" for mode, why in unmeasured.items()))
    read, stated = (state.get("servers") or {}).get(model) or {}, cfg.models[model].build
    try:
        return ScreenEvidence(
            build=build_name(stated.model), published=date.today().isoformat(), fingerprint=state["fingerprint"],
            dataset=DatasetRecord(name=dataset, questions=len(cases), answerable=sum(c.answerable for c in cases)),
            tuning=PartCounts(cases=len(tuning), answerable=sum(c.answerable for c in tuning)),
            made_up_measured=any(not case.answerable for case in tuning),
            model_build=ModelBuildRecord(model=stated.model, quantization=stated.quantization, server=read.get("server"),
                                         server_version=read.get("server_version"), gpu=stated.gpu,
                                         context_window=read.get("context_window")),
            engine_build=EngineBuildRecord(version=importlib.metadata.version("mnemiq"),
                                           commit=state["engine_build"].get("commit"),
                                           source_sha=state["engine_build"]["source_sha"]),
            rule=ScreenRule(screen_alpha=cfg.search.screen_alpha, max_more_wrong=cfg.propose.max_more_wrong,
                            max_more_made_up=cfg.propose.max_more_made_up, max_errors=cfg.sweep.max_errors,
                            repeats=repeats),
            start="defaults", modes_measured=list(measured), unmeasured_modes=unmeasured, measured=measured,
            versions=versions)
    except ValidationError as exc:
        raise SweepConfigError(f"the screen evidence would not be valid ({_reasons(exc)})") from None


def _ended(cfg: SweepConfig, model: str, state: dict, repeats: int, planned: dict[str, list]) -> list[str]:
    """Each mode whose screen is still running: a planned arm, the start included, with a run up to `repeats` that
    neither holds every row it owes nor is marked invalid. Empty once the sweep's record says it finished."""
    if state.get("finished"):
        return []
    owed = set(_owed(cfg, "screen"))
    running = []
    for mode, arms in planned.items():
        if _no_room(state, model, mode):
            continue
        folders = {profile_id: folder for profile_id, _, folder in _arm_folders(cfg, model, "screen", mode)}
        for arm in arms:
            folder = folders.get("start" if not arm.changes else arm.profile_id)
            runs = _runs(folder, mode, repeats) if folder is not None else {}
            if any(number not in runs or not (runs[number].invalid or {r.get("id") for r in runs[number].rows} == owed)
                   for number in range(1, repeats + 1)):
                running.append(mode)
                break
    return running


def publish_screen(cfg: SweepConfig, model: str, dataset: str) -> Path:
    """Write the screen evidence of `model`'s build into the starters folder from the search `cfg`, and return its
    path. The search started from the engine's defaults and its screen has ended; its later rounds need not have run.

    Every refusal comes before any evidence is written, in this order: a dataset label a starter could not carry; a
    model the sweep did not run; no sweep in the out folder; the out folder held by a run or a proposal (its lock then
    held to the end); a key variable not set; a sweep run under another config; no checkout; an engine other than the
    sweep's, by source hash; a start other than the engine's defaults; a strategy with no screen; `[propose]` bounds
    that are not both 0; a screen not ended; a build not read and stated whole, or one that may not be published; no
    measured mode; evidence the schema refuses; and the starters folder, while another publisher holds its lock."""
    if len(dataset) > DATASET_LABEL_MAX or not re.fullmatch(DATASET_LABEL_PATTERN, dataset):
        raise SweepConfigError(f"--dataset {dataset!r} is not a label screen evidence can carry: it names the "
                               f"questions, so it is 1 to {DATASET_LABEL_MAX} printable ASCII characters, not all "
                               "spaces, with no / or \\")
    if model not in cfg.models:
        raise SweepConfigError(f"{cfg.path}: model {model!r} is not one this sweep ran; it ran {', '.join(cfg.models)}")
    out = Path(cfg.sweep.out).resolve()
    if not (out / SWEEP).exists():
        raise SweepConfigError(f"{out} holds no sweep ({SWEEP}): run the search before publishing its screen")
    with _sole(out / OUT_LOCK, SweepConfigError(
            f"{out} is in use by a run or a proposal of this sweep; publish again once it has ended")):
        return _publish(cfg, model, dataset)


def _publish(cfg: SweepConfig, model: str, dataset: str) -> Path:
    from mnemiq.sweep.plan import screen_round
    from mnemiq.sweep.propose import _keys_set

    _keys_set(cfg, [model])
    state = sweep_record(cfg)
    if state.get("fingerprint") != fingerprint(cfg):
        raise SweepConfigError(f"{cfg.sweep.out}/{SWEEP}: this sweep was run under another config, so its rows are "
                               "not this config's to publish. Put the config back, or publish another out folder.")
    if engine_commit() is None:
        raise SweepConfigError("publishing writes into the engine's source: run it from a checkout")
    running, ran = engine_build(), state.get("engine_build") or {}
    if ran.get("source_sha") != running["source_sha"]:
        raise SweepConfigError(f"the sweep ran on engine {_engine(ran)}, and this is {_engine(running)}: publish "
                               "from a checkout at the sweep's commit")
    if start_profile(cfg, model) != (None, None):
        raise SweepConfigError("screen evidence is published only from a search started from the engine's defaults, "
                               "and this one starts from a profile")
    if cfg.search.strategy != "screen-then-grid":
        raise SweepConfigError(f"[search] strategy {cfg.search.strategy!r} has no screen to publish")
    if cfg.propose.max_more_wrong or cfg.propose.max_more_made_up:
        raise SweepConfigError("[propose] bounds must both be 0 for screen evidence, so that a kept value never means "
                               "more wrong or made-up answers were allowed")
    repeats, undecided = report_repeats(cfg)
    if undecided is not None and not state.get("finished"):
        raise SweepConfigError("the screen has not decided how many runs each arm owes yet, so its arms cannot be read "
                               "at their own count: publish once its first round has ended")
    deployments, screen = baselines(cfg), screen_arms(cfg)
    planned, refused = {}, {}
    for mode in cfg.modes:
        # The screen alone: its grid is not this file's, and a wide space's grid is too large to build.
        planned[mode], skipped = screen_round(cfg, model, mode, screen, deployments)
        refused[mode] = [next(iter(arm.changes)) for arm, _ in skipped if arm.changes]
    if running_modes := _ended(cfg, model, state, repeats, planned):
        raise SweepConfigError(f"the screen has not ended in {', '.join(running_modes)}: publish once it has")
    _whole_build(model, [(cfg, state)])
    _publishable_build(model, _build_of(cfg, model, state))
    _, records = report(cfg, "screen", repeats=repeats, controls=False)
    record = screen_record(cfg, model, dataset, state=state, records=records, refused=refused)
    with tempfile.TemporaryDirectory(prefix="mnemiq-screen-") as scratch:
        staged = Path(scratch) / f"{record.build}{SCREEN_SUFFIX}"
        staged.write_bytes((record.model_dump_json(indent=2) + "\n").encode("utf-8"))
        read_screen_evidence(record.build, Path(scratch))
        folder = _folder(None)
        with _sole(folder / PUBLISH_LOCK, SweepConfigError(
                f"{folder} is in use by another publisher; publish again once it has ended")):
            # Under the lock, so no starter publish can point to the file between this check and the move. Each
            # starter's evidence is read as plain JSON, not through its own checks, so a starter that no longer loads
            # (its file edited, say) still keeps the screen it points to: repairing it must not find that screen gone.
            for starter in profiles.starter_names(folder):
                evidence = folder / f"{starter}{EVIDENCE_SUFFIX}"
                if not evidence.exists() and not evidence.is_symlink():
                    continue   # no evidence, so no pointer
                try:
                    held = json.loads(evidence.read_bytes())
                except (OSError, ValueError):
                    raise SweepConfigError(f"cannot tell whether the starter {starter!r} points to {staged.name}: its "
                                           "evidence cannot be read") from None
                pointed = held.get("screen") if isinstance(held, dict) else None
                if isinstance(pointed, dict) and pointed.get("file") == staged.name:
                    raise SweepConfigError(f"the starter {starter!r} points to {staged.name}, so replacing it would "
                                           "leave that starter naming numbers that no longer exist: publish that "
                                           "starter again from another search first")
            _clear_stale_copies(folder)
            _move_in(staged, folder)
    return folder / staged.name

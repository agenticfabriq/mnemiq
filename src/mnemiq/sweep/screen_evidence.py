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

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, Field, ValidationError, model_validator

from mnemiq import profiles
from mnemiq.profiles import _NAME
from mnemiq.sweep.config import SweepConfigError
from mnemiq.sweep.starters import (
    Counts, DatasetRecord, Day, DeploymentKey, EngineBuildRecord, ModelBuildRecord, PartCounts, _reasons, _Record,
)

SCREEN_SUFFIX = ".screen.json"

# The modes a screen measures: deep runs five candidates a question and is not screened.
ScreenedMode = Literal["instant", "thinking"]
Unmeasured = Literal["no_room", "start_refused"]
BuildName = Annotated[str, Field(pattern=_NAME.pattern + "$")]
SettingName = Annotated[str, Field(pattern=r"^[a-z_]+$")]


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
    setting: SettingName
    value: TomlLiteral
    valid: bool
    runs: list[ScreenRun]
    pairs: list[ScreenPair]
    kept: bool


class RefusedArm(_Record):
    """A value the engine refused in this mode, before anything ran: no numbers, and not the engine's message."""

    setting: SettingName
    value: TomlLiteral


class ScreenMode(_Record):
    start: list[ScreenRun]
    start_values: dict[SettingName, TomlLiteral]   # each screened setting's value at the start: the default then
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

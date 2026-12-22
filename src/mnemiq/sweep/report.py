"""What a sweep's rows say: each arm tallied and compared with the start question by question, another system's answers
graded beside them, a table for each model and mode, and the values the screen keeps for the grid.

Each row counts as exactly one of these:

- right (`correct` or `correct_facts`; `correct` alone is strict), wrong, made up (an answer to a question whose case
  says it has none), or declined;
- failed: the arm's own failure (`error_kind` "answer"), such as SQL the source rejected at every repair. The case was
  measured, and the arm did not get it right;
- an error: a model endpoint or the source failed us (`error_kind` "endpoint" or "source"), so the case was not
  measured;
- unjudged: the answer went out while its judge could not be reached (`verify_layer` "judge_unavailable"), so it is no
  measure of the arm as it was set, whatever the grader made of it;
- ungraded: the row holds no outcome this report can read. `run_case` gives every row one of its outcomes, a grading
  that could not be done included (an error, which the row says is the source's), so no row an arm or a control writes
  today is ungraded.

Errors, unjudged and ungraded rows are the cases an arm did not measure, and an arm with more of them than
`max_errors` is not valid. Paired with the start, a row is right or it is not: failed, declined, wrong, an error and
unjudged are all not right.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple

from mnemiq import redact
from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.agent.loop import AgentAnswer
from mnemiq.contract import IdentityContext, Trace
from mnemiq.eval.harness import CaseResult, Outcome, run_case
from mnemiq.runtime import source_adapter
from mnemiq.sweep.arms import ROUNDS, arm_from_profile, start_settings
from mnemiq.sweep.config import (
    SWEEP, Control, SweepConfig, SweepConfigError, control_answers, deployment_settings, fingerprint, load_questions,
    scrub_credentials, start_profile, sweep_record,
)
from mnemiq.sweep.plan import TIMING_CASES
from mnemiq.sweep.run import INVALID, PROFILE, ROWS, VOTE_FIELDS, _identity, _rows_so_far
from mnemiq.sweep.split import saved_split, split
from mnemiq.sweep.stats import mcnemar_p, mcnemar_p_one_sided

_RIGHT = frozenset({Outcome.CORRECT, Outcome.CORRECT_FACTS})
_DECLINED = frozenset({Outcome.DEFERRED_CORRECTLY, Outcome.DEFERRED_WRONGLY})
_READ = _RIGHT | _DECLINED | {Outcome.WRONG, Outcome.ERROR}
_UNMEASURED = ("errors", "unjudged", "ungraded")
# The part of the questions each round runs on, when it is not the tuning part.
_ROUND_PART = {"confirm": "held_out"}
# The rounds that search, which a model and mode leaves once its start shows it has no room.
_SEARCH_ROUNDS = ("screen", "grid")
_COLUMNS = ("Right", "Strict", "Wrong", "Made up", "Declined", "Failed", "Errors", "Ungraded", "Unjudged", "Median s",
            "Median s to rows", "Prompt tokens")
_COUNTED = ("right", "strict", "wrong", "made_up", "declined", "failed", "errors", "ungraded", "unjudged")


@dataclass(frozen=True)
class Tally:
    """One run of an arm, or a control's answers, in one mode. Times are medians over the rows that have one, and
    prompt tokens a mean over the rows that count them."""

    valid: bool
    cases: int
    right: int
    strict: int
    wrong: int
    made_up: int
    declined: int
    failed: int
    errors: int
    ungraded: int
    unjudged: int
    median_ms: float | None
    median_rows_ms: float | None
    prompt_tokens: float | None  # per question
    versions: list[str]


class ArmFileError(SweepConfigError):
    """An arm's own profile file cannot be read back as the arm its folder names: it cannot be read, or it holds another
    arm's settings. Its rows cannot be read against it."""


class Pair(NamedTuple):
    """One run of an arm against the same run of the start: the questions the arm alone got right (`only`), those the
    start alone did (`other`), and the exact two-sided McNemar p."""

    only: int
    other: int
    p: float


def _kind(row: Mapping) -> str:
    """What one row counts as, in the module's terms."""
    outcome = row.get("outcome")
    if outcome not in _READ:
        return "ungraded"
    if outcome == Outcome.ERROR and row.get("error_kind") != "answer":
        return "errors"  # the endpoint's, the source's, or a row that does not say whose
    if row.get("verify_layer") == "judge_unavailable":
        return "unjudged"
    if outcome == Outcome.ERROR:
        return "failed"
    if outcome in _RIGHT:
        return "right"
    if outcome == Outcome.WRONG:
        return "made_up" if row.get("made_up") else "wrong"
    return "declined"  # the outcomes `_READ` leaves are the two declines


def _right(row: Mapping) -> bool:
    return _kind(row) == "right"


def _median(values: Iterable[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return statistics.median(known) if known else None


def _mean(values: Iterable[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return statistics.fmean(known) if known else None


def tally(rows: Iterable[Mapping], mode: str, *, cases: Mapping[str, str | None] | None = None, max_errors: int = 0,
          invalid: bool = False, versioned: bool = True) -> Tally:
    """The rows of one run in `mode`, counted.

    `cases` maps each case the run owes to the deployment it reads (None with one env file); by default it is the rows'
    own cases, read as one deployment. The run is valid when it holds one row for each case and no other, the cases it
    did not measure are at most `max_errors`, it is not `invalid` (a pinned file moved), and, when `versioned`, the rows
    of each deployment hold one profile version: a profile's version holds deployment settings, so a sweep over several
    deployments may stamp one version each. A control's rows hold no version.
    """
    mine = [row for row in rows if row.get("mode") == mode]
    owed = dict(cases) if cases is not None else {row.get("id"): None for row in mine}
    ids = [row.get("id") for row in mine]
    kinds = Counter(_kind(row) for row in mine)
    by_deployment: dict[str | None, set] = defaultdict(set)
    for row in mine:
        by_deployment[owed.get(row.get("id"))].add(row.get("profile_version"))
    one_version = all(len(held) == 1 and None not in held for held in by_deployment.values())
    complete = bool(owed) and len(ids) == len(set(ids)) and set(ids) == set(owed)
    unmeasured = sum(kinds[kind] for kind in _UNMEASURED)
    return Tally(
        valid=complete and not invalid and (one_version or not versioned) and unmeasured <= max_errors,
        cases=len(owed),
        right=kinds["right"],
        strict=sum(_right(row) and row.get("outcome") == Outcome.CORRECT for row in mine),
        wrong=kinds["wrong"],
        made_up=kinds["made_up"],
        declined=kinds["declined"],
        failed=kinds["failed"],
        errors=kinds["errors"],
        ungraded=kinds["ungraded"],
        unjudged=kinds["unjudged"],
        median_ms=_median(row.get("ms") for row in mine),
        median_rows_ms=_median(row.get("rows_ms") for row in mine),
        prompt_tokens=_mean(row.get("prompt_tokens") for row in mine),
        versions=sorted({row["profile_version"] for row in mine if row.get("profile_version") is not None}),
    )


def pair(start_rows: Iterable[Mapping], arm_rows: Iterable[Mapping]) -> Pair:
    """One run of an arm against one run of the start, over the cases and modes both answered."""
    start = {(row.get("id"), row.get("mode")): _right(row) for row in start_rows}
    only = other = 0
    for row in arm_rows:
        key = (row.get("id"), row.get("mode"))
        if key in start:
            only += _right(row) and not start[key]
            other += start[key] and not _right(row)
    return Pair(only, other, mcnemar_p(only, other))


def pair_runs(start_runs: Mapping[int, Sequence[Mapping]], arm_runs: Mapping[int, Sequence[Mapping]]) -> dict[int, Pair]:
    """Each run of an arm against the start's run of the same number, for each number both have: run k of an arm ran
    beside run k of the start, under the same load on the server."""
    return {number: pair(start_runs[number], arm_runs[number]) for number in sorted(arm_runs) if number in start_runs}


def _answering(answer: dict, identity: IdentityContext):
    """An engine that gives `answer` to whatever it is asked: the control's SQL, as an answer's trace carries what ran,
    or a decline."""
    def engine(question: str) -> AgentAnswer:
        if answer.get("declined"):
            return AgentAnswer(answer="(the control declined)", deferred=True)
        trace = Trace(question=question, plan_sql=answer["sql"], target_sql=answer["sql"], result_shape="table",
                      timing={}, enrichment_version="control", identity=identity)
        return AgentAnswer(answer="(the control's SQL)", trace=trace)

    return engine


def _control_error_kind(result: CaseResult) -> str | None:
    """Who failed a control's row that is an error. The gold ran and the control's SQL did not: the control's own
    failure, as an arm's SQL the source rejects is the arm's. Otherwise the grading failed, the gold query or a reading of
    the two results, and that is the source's."""
    if result.outcome != Outcome.ERROR:
        return None
    return "answer" if result.gold_row_count is not None and not result.executed else "source"


def control_runs_on(control: Control, settings, where: str) -> Literal["deployment", "sqlite"]:
    """Where a control's SQL runs for one deployment (`where` names it): on the deployment's own adapter, or on
    SQLite's own driver. `executor = "engine"` always takes the deployment's adapter, mnemiq's DuckDB executor for a
    SQLite or Postgres source. `"native"`, the default, runs the SQL as the system that wrote it ran it: a SQLite source
    on the stdlib driver, a DuckDB or Oracle source on its adapter, which is already that engine. A native control is
    refused where there is no native executor: a Postgres source, or a deployment of several sources, which only the
    engine's DuckDB reads together."""
    if control.executor == "engine":
        return "deployment"
    specs = settings.source_specs()
    fix = f'set executor = "engine" on the control {control.name!r} to grade it on mnemiq\'s DuckDB executor'
    if len(specs) > 1:
        raise SweepConfigError(f"{where} reads more than one source, which only the engine's DuckDB executor reads "
                               f"together, so a control's SQL has no native executor there: {fix}")
    if not specs or specs[0].kind in ("duckdb", "oracle"):  # none: opening the deployment says why
        return "deployment"
    if specs[0].kind == "sqlite":
        return "sqlite"
    raise SweepConfigError(f"{where} reads a {specs[0].kind} source, and mnemiq has no native {specs[0].kind} executor "
                           f"for a control's SQL: {fix}")


def _opened(open_source, settings, where: str, control: Control):
    """`open_source()`, or a sentence naming the deployment and the control when it cannot be opened (a refusal
    already in a sentence passes as it is)."""
    try:
        return open_source()
    except SweepConfigError:
        raise
    except Exception as exc:  # noqa: BLE001 -- an attach error can quote a DSN, so none is passed on as it is
        said = redact.scrub_credentials(scrub_credentials(str(exc), settings))
    # Raised after the `except`, so the attach error is not kept as its context.
    raise SweepConfigError(f"{where}'s source cannot be opened to grade the control {control.name!r}: {said}")


def grade_control(cfg: SweepConfig, control: Control) -> list[dict]:
    """A control's answers, read as `load_config` checked them (`control_answers`), each graded by `run_case`, as rows
    like an arm's with no mode, no version, no time and no tokens. A decline is graded as a decline. The control's SQL
    runs where `control_runs_on` says, its source's own executor unless it says `executor = "engine"`; the gold runs on
    the deployment's adapter either way. Every deployment the answers read is decided before any source is opened or
    any answer graded, so a refusal never comes partway. Each source is opened read-only whatever the deployment
    allows, since nothing checks a control's SQL before it runs."""
    cases = {case.id: case for case in load_questions(cfg)}
    answers = control_answers(control, cases)
    identity = _identity(cfg)

    def deployment_of(answer: dict) -> str | None:
        return cases[answer["id"]].db_id if cfg.dataset.deployments is not None else None

    decided: dict[str | None, tuple[object, str, str]] = {}
    for answer in answers:
        db_id = deployment_of(answer)
        if db_id not in decided:
            settings = deployment_settings(cfg, db_id)
            where = f"the deployment for {db_id!r}" if db_id is not None else "the deployment"
            # reading the manifest can fail before any source opens: refused in the same sentence as a failed open. Read
            # once, here: the gold's adapter and the control's file are taken from this one reading.
            settings = _opened(settings.pin_sources, settings, where, control)
            decided[db_id] = (settings, where, _opened(partial(control_runs_on, control, settings, where), settings,
                                                       where, control))
    gold_adapters: dict[str | None, object] = {}
    control_adapters: dict[str | None, object] = {}
    rows = []
    try:
        for answer in answers:
            case = cases[answer["id"]]
            db_id = deployment_of(answer)
            if db_id not in gold_adapters:
                settings, where, runs_on = decided[db_id]
                gold_adapters[db_id] = _opened(partial(source_adapter, settings, read_only=True), settings, where,
                                               control)
                control_adapters[db_id] = gold_adapters[db_id] if runs_on == "deployment" else _opened(
                    partial(SQLiteAdapter, settings.source_specs()[0].target), settings, where, control)
            result = run_case(case, _answering(answer, identity), control_adapters[db_id], gold_adapters[db_id])
            rows.append({
                "id": case.id, "mode": None, "outcome": str(result.outcome),
                "made_up": not case.answerable and result.outcome == Outcome.WRONG, "sql": result.sql,
                "ms": None, "rows_ms": None, "calls": None, "prompt_tokens": None, "completion_tokens": None,
                "profile_version": None, "engine_build": None, "error_kind": _control_error_kind(result),
                "model_error": None, "verify_layer": None, **{name: None for name in VOTE_FIELDS},
            })
    finally:
        # the control's adapter is the gold's when it runs on the deployment: close each object once
        for adapter in {id(a): a for a in [*gold_adapters.values(), *control_adapters.values()]}.values():
            close = getattr(adapter, "close", None)
            if close is not None:
                close()
    return rows


@dataclass(frozen=True)
class _Run:
    rows: list[dict]
    invalid: bool


def _run_numbers(folder: Path) -> list[int]:
    found = (path.name.removeprefix("run-") for path in folder.glob("run-*") if path.is_dir())
    return sorted(int(number) for number in found if number.isdigit())


def _arm_folders(cfg: SweepConfig, model: str, round: str, mode: str) -> list[tuple[str, tuple[str, ...], Path]]:
    """Each arm `run_arm` ran for `model` in `round` with `mode` among its modes, as its profile id, its modes and its
    folder (`arm_folder` less the run)."""
    base = Path(cfg.sweep.out) / model / round
    if not base.is_dir():
        return []
    found = []
    for modes_folder in sorted(path for path in base.iterdir() if path.is_dir()):
        modes = tuple(modes_folder.name.split("+"))
        if mode in modes:
            found += [(arm.name, modes, arm) for arm in sorted(path for path in modes_folder.iterdir() if path.is_dir())]
    return found


def _runs(folder: Path, mode: str, count: int) -> dict[int, _Run]:
    """Runs 1 to `count` of the arm in `folder`, those that have a folder, with their rows in `mode`."""
    return {number: _Run([row for row in _rows_so_far(folder / f"run-{number}" / ROWS) if row.get("mode") == mode],
                         (folder / f"run-{number}" / INVALID).exists())
            for number in range(1, count + 1) if (folder / f"run-{number}").is_dir()}


def _start_round(cfg: SweepConfig, round: str) -> str:
    """The round whose start the arms of `round` are compared with. A grid that follows a screen has no start of its
    own, and is compared with the screen's; a grid run with no screen before it runs its own start."""
    return "screen" if round == "grid" and cfg.search.strategy == "screen-then-grid" else round


def _owed(cfg: SweepConfig, round: str) -> dict[str, str | None]:
    """The cases each arm of `round` owes a row for, each to the deployment it reads: from the split the sweep saved,
    read back and verified (`saved_split`), once a run has started it, else as `split` draws it. The timing round owes
    the first `TIMING_CASES` cases to tune on."""
    parts = saved_split(cfg)
    if parts is None:
        parts = split(cfg, load_questions(cfg))
    part = parts[_ROUND_PART.get(round, "tuning")]
    if round == "timing":
        part = part[:TIMING_CASES]
    return {case.id: case.db_id if cfg.dataset.deployments is not None else None for case in part}


def _out_of_room(cfg: SweepConfig) -> set[tuple[str, str]]:
    """Each model and mode whose search the sweep's record, `sweep.json`, says stopped for want of room."""
    record = Path(cfg.sweep.out) / SWEEP
    state = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    return {(model, mode) for model, modes in (state.get("room") or {}).items() for mode, room in modes.items()
            if isinstance(room, dict) and room.get("stopped") == "no room"}


def decided_repeats(cfg: SweepConfig, state: dict | None = None) -> int:
    """How many runs each arm owes: the config's count, or under `auto` the count the first round decided, as the
    sweep's record (`state`, by default its `sweep.json`) holds it.

    A search that stopped for want of room everywhere ran each start once and never decided, and is read at one run.
    Raises when nothing has decided yet, and refuses a `sweep.json` written under another config, whatever `repeats`
    says: its rows are not this config's to read.
    """
    if state is None:
        record = Path(cfg.sweep.out) / SWEEP
        state = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
        if state and state.get("fingerprint") != fingerprint(cfg):
            raise SweepConfigError(f"{record}: this sweep was run under another config, so its rows, and how many runs "
                                   "its arms owe, are not this config's to read. Put the config back, or pass "
                                   "repeats=.")
    if isinstance(cfg.sweep.repeats, int):
        return cfg.sweep.repeats
    if "repeats" in state:
        return state["repeats"]
    if state.get("stopped") == "no room":
        return 1
    starts = state.get("starts")
    if isinstance(starts, dict) and starts and all(why is not None for known in starts.values()
                                                   for why in known.values()):
        reasons = "; ".join(f"{model}, {mode}: {why}" for model, known in starts.items() for mode, why in known.items())
        raise SweepConfigError(f"no start ran in this sweep: the engine refused the start of every model in every mode "
                               f"({reasons}), so there is nothing to read")
    raise ValueError('[sweep] repeats is "auto", and the first round has not decided yet how many runs each arm owes: '
                     "pass repeats=, or run the first round to its end")


def report_repeats(cfg: SweepConfig) -> tuple[int, str | None]:
    """How many runs a report reads each arm at, and the note that says why when it is not a decided count: the
    config's own count, else the count the first round recorded in `sweep.json`. Before anything has decided one (the
    first round has not ended, or no start ran), each arm is read at one run, and the note says so. A `sweep.json`
    written under another config is refused whatever the count."""
    state = sweep_record(cfg)
    if state and state.get("fingerprint") != fingerprint(cfg):
        raise SweepConfigError(f"{cfg.sweep.out}/{SWEEP}: this sweep was run under another config, so its rows are "
                               "not this config's to read. Put the config back, or report on another out folder.")
    if isinstance(cfg.sweep.repeats, int):
        return cfg.sweep.repeats, None
    try:
        return decided_repeats(cfg, state), None
    except SweepConfigError as exc:  # no start ran: the engine refused every one, and the message says why
        why = str(exc)
        return 1, f"{why[:1].upper()}{why[1:]}. With no count of runs decided, each arm is read at one run."
    except ValueError:
        return 1, ('[sweep] repeats is "auto", and the first round has not yet decided how many runs each arm owes, '
                   "so each arm is read at one run.")


def _against(pairs: dict[int, Pair], tallies: Mapping[int, Tally], start: Mapping[int, Tally]) -> list[dict]:
    """Each run's pair with the start, and how many more wrong and made-up answers it gave than that run of the
    start."""
    return [{"run": number, "only": found.only, "other": found.other, "p": found.p,
             "more_wrong": tallies[number].wrong - start[number].wrong,
             "more_made_up": tallies[number].made_up - start[number].made_up}
            for number, found in pairs.items()]


def _start_readable(cfg: SweepConfig, model: str) -> None:
    """Refuse, naming it, a start profile file of `model` that cannot be read: each arm's changes are read against the
    start's settings, so the fault is the start's, not the arm's file's."""
    path = start_profile(cfg, model)[0]
    if path is None:
        return
    try:
        start_settings(cfg, model)
    except (OSError, ValueError, KeyError) as exc:   # the engine's reader refusing the file included
        why = "it is gone" if not Path(path).is_file() else str(exc)
        raise SweepConfigError(f"{path}, the start profile file of model {model!r}, cannot be read ({why}), so no "
                               "arm's changes from the start can be read back") from None


def _table_records(cfg: SweepConfig, model: str, mode: str, round: str, owed: Mapping[str, str | None],
                   controls: list[tuple[str, list[dict]]], repeats: int) -> list[dict]:
    start_round = _start_round(cfg, round)
    start = next((folder for profile_id, _, folder in _arm_folders(cfg, model, start_round, mode)
                  if profile_id == "start"), None)
    arms = [found for found in _arm_folders(cfg, model, round, mode) if found[0] != "start"]

    def counted(runs: Mapping[int, _Run]) -> dict[int, Tally]:
        return {number: tally(runs[number].rows if number in runs else [], mode, cases=owed,
                              max_errors=cfg.sweep.max_errors, invalid=number in runs and runs[number].invalid)
                for number in range(1, repeats + 1)}

    def record(arm: str | None, label: str, control: str | None, changes: dict, runs: Mapping[int | None, Tally],
               against: list[dict]) -> dict:
        return {"model": model, "mode": mode, "round": start_round if arm == "start" else round, "arm": arm,
                "label": label, "control": control, "changes": changes,
                "valid": all(each.valid for each in runs.values()),
                "runs": [{"run": number, **asdict(each)} for number, each in runs.items()], "pairs": against}

    if arms:
        _start_readable(cfg, model)
    records = []
    start_runs = _runs(start, mode, repeats) if start is not None else {}
    start_tallies = counted(start_runs)
    if start is not None:
        records.append(record("start", "start", None, {}, start_tallies, []))
    start_rows = {number: run.rows for number, run in start_runs.items()}
    found = []
    for profile_id, modes, folder in arms:
        profile = next((folder / f"run-{number}" / PROFILE for number in _run_numbers(folder)
                        if (folder / f"run-{number}" / PROFILE).exists()), None)
        try:
            arm = arm_from_profile(cfg, model, round, modes, profile_id, profile) if profile is not None else None
        except (OSError, ValueError) as exc:  # the engine's reader refusing the file included (`ProfileFileError`)
            raise ArmFileError(f"{profile}, the profile file of an arm that ran, cannot be read back as that arm "
                               f"({exc}), so its rows cannot be read against it") from None
        runs = _runs(folder, mode, repeats)
        tallies = counted(runs)
        pairs = pair_runs(start_rows, {number: run.rows for number, run in runs.items()})
        found.append(record(profile_id, arm.label if arm is not None else profile_id, None,
                            dict(arm.changes) if arm is not None else {}, tallies,
                            _against(pairs, tallies, start_tallies)))
    records += sorted(found, key=lambda each: each["label"])
    for name, rows in controls:
        # One set of answers, read against each run of the start.
        stamped = [row | {"mode": mode} for row in rows if row["id"] in owed]
        once = tally(stamped, mode, cases=owed, max_errors=cfg.sweep.max_errors, versioned=False)
        pairs = {number: pair(start_rows[number], stamped) for number in sorted(start_rows)}
        records.append(record(None, name, name, {}, {None: once},
                              _against(pairs, {number: once for number in pairs}, start_tallies)))
    return records


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}"


def printed_p(pair: Mapping, *, one_sided: bool) -> str:
    """A pair's p as the report prints it: the screen's one-sided p, which it keeps arms by, worked out from the pair's
    counts, or the two-sided p the record holds. The sweep guide shows a p only through this, so the two never
    differ."""
    p = mcnemar_p_one_sided(pair["only"], pair["other"]) if one_sided else pair["p"]
    return f"{p:.3g}"


def _cells(record: dict, repeats: int, *, kept: str | None, one_sided: bool) -> list[str]:
    """A record's row of the table. `kept` is its Kept cell, None in a round with no such column; `one_sided` shows each
    run's one-sided p in place of the two-sided one."""
    def each(show) -> str:
        return " / ".join(show(run) for run in record["runs"])

    label = f"control: {record['label']}" if record["control"] is not None else record["label"]
    cells = [label.replace("|", "\\|"), "yes" if record["valid"] else "no", *([kept] if kept is not None else [])]
    cells += [each(lambda run, name=name: str(run[name])) for name in _COUNTED]
    cells += [each(lambda run: _seconds(run["median_ms"])), each(lambda run: _seconds(run["median_rows_ms"])),
              each(lambda run: "-" if run["prompt_tokens"] is None else f"{run['prompt_tokens']:.0f}")]
    pairs = {found["run"]: found for found in record["pairs"]}
    for number in range(1, repeats + 1):
        found = pairs.get(number)
        if found is None:
            cells += ["-", "-"]
            continue
        cells += [f"{found['only']}/{found['other']}", printed_p(found, one_sided=one_sided)]
    return cells


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(cfg: SweepConfig, model: str, mode: str, round: str, records: list[dict], repeats: int) -> str:
    """One model and mode's table. The screen's shows the one-sided p it decides by, and marks each arm it keeps by
    the rule `kept_values` keeps by."""
    screen = round == "screen"
    start = next((record for record in records if record["arm"] == "start"), None)
    p = "p (one-sided)" if screen else "p"
    columns = ["Arm", "Valid", *(["Kept"] if screen else []), *_COLUMNS,
               *(f"Run {number} {what}" for number in range(1, repeats + 1) for what in ("only/other", p))]
    lines = [f"## {model}, {mode}: {round}", "", _line(columns), "|" + "|".join("---" for _ in columns) + "|"]
    for record in records:
        kept = None
        if screen:
            arm = record["control"] is None and record["arm"] != "start"
            kept = ("yes" if _kept(cfg, record, start) else "no") if arm else "-"
        lines.append(_line(_cells(record, repeats, kept=kept, one_sided=screen)))
    if round == "check" and not cfg.search.check_defaults:
        lines += ["", "Check mode without defaults ([search] check_defaults = false): no defaults arm ran, so no arm "
                      "is compared with the start."]
    return "\n".join(lines)


def graded_controls(cfg: SweepConfig) -> list[tuple[str, list[dict]]]:
    """Each control's name and its rows, graded once (`grade_control`), for `report` to read in several rounds."""
    return [(control.name, grade_control(cfg, control)) for control in cfg.control]


def report(cfg: SweepConfig, round: str, *, repeats: int | None = None,
           controls: bool | Sequence[tuple[str, list[dict]]] = True) -> tuple[str, list[dict]]:
    """A markdown table for each model and mode of `round`, and its rows as records.

    A table holds the start, each arm the round ran, then each control. Its columns are Valid, Right, Strict, Wrong,
    Made up, Declined, Failed, Errors, Ungraded, Unjudged, Median s, Median s to rows and Prompt tokens (per question),
    each cell giving every run's value in turn, and, against the start, only/other and p for each run. The screen's
    table also marks the arms whose value it keeps (Kept), and its p is the one-sided p it decides by; every other
    round's is the two-sided p. A grid that follows a screen is compared with the screen's start. The timing round is
    read against the first `TIMING_CASES` cases to tune on, which is all it times, and at one run, which is all it runs.

    Each arm's label and changes are read back from the profile file its run wrote (`arm_from_profile`). A file that
    cannot be read, or that this config would not have written for that folder, is refused (`ArmFileError`).

    `controls=False` leaves the controls out, ungraded: no control decides what the screen keeps, so the grid reads its
    kept values that way, without running a control's SQL. `controls` may also be the controls as `graded_controls`
    gave them, so that several rounds are read on one grading.

    `repeats` is how many runs each arm owes, and an arm short of one is not valid. By default it is the config's
    `repeats` when that is a number, else the count the first round decided, from the sweep's record
    (`decided_repeats`); one run when the search stopped for want of room before it decided. Before then it must be
    passed: the folders alone cannot tell an arm's missing run from a second run no arm has had yet. In the screen and
    the grid, a model and mode whose search the record says stopped for want of room is read at one run whatever
    `repeats` says: the search stopped once its start's first run was in, so that run is all its arms owed, and a
    valid first run is a valid start there.

    A record holds the model, mode, round, `arm` (its profile id; None for a control), `label`, `control` (its name, or
    None), `changes` (each setting the arm changes from the start, to its value), `valid` (in every run), `runs` (each
    run's tally, with its number; a control's one tally has none) and `pairs` (each run against the start's run of the
    same number: `only`, `other`, `p`, `more_wrong` and `more_made_up`).
    """
    if round not in ROUNDS:
        raise ValueError(f"{round!r} is not a round; the rounds are {', '.join(ROUNDS)}")
    if round == "timing":
        repeats = 1
    elif repeats is None:
        repeats = decided_repeats(cfg)
    if repeats < 1:
        raise ValueError("an arm owes at least one run")
    owed = _owed(cfg, round)
    stopped = _out_of_room(cfg) if round in _SEARCH_ROUNDS else set()
    if isinstance(controls, bool):
        graded = graded_controls(cfg) if controls else []
    else:
        graded = list(controls)
    tables, records = [], []
    for model in cfg.models:
        for mode in cfg.modes:
            runs = 1 if (model, mode) in stopped else repeats
            mine = _table_records(cfg, model, mode, round, owed, graded, runs)
            if mine:
                tables.append(_table(cfg, model, mode, round, mine, runs))
                records += mine
    return "\n\n".join(tables) + ("\n" if tables else ""), records


def _kept(cfg: SweepConfig, record: dict, start: dict | None) -> bool:
    """Whether the screen keeps a one-change arm's value: the arm and its start are valid, and in every run the arm
    wins more of the discordant questions than it loses, with a one-sided p below `screen_alpha`, and adds no more wrong
    or made-up answers than `[propose]` allows."""
    if start is None or not start["valid"] or not record["valid"] or len(record["changes"]) != 1:
        return False
    pairs = record["pairs"]
    return len(pairs) == len(record["runs"]) and all(
        found["only"] > found["other"]
        and mcnemar_p_one_sided(found["only"], found["other"]) < cfg.search.screen_alpha
        and found["more_wrong"] <= cfg.propose.max_more_wrong
        and found["more_made_up"] <= cfg.propose.max_more_made_up
        for found in pairs)


def kept_values(cfg: SweepConfig, records: Iterable[dict]) -> dict[tuple[str, str], dict[str, list]]:
    """For each model and mode the screen ran, each setting to the values its screen kept, in `grid_arms`'s form."""
    records = list(records)
    starts = {(record["model"], record["mode"]): record for record in records
              if record["round"] == "screen" and record["arm"] == "start"}
    kept: dict[tuple[str, str], dict[str, list]] = {}
    for record in records:
        if record["round"] != "screen" or record["control"] is not None:
            continue
        values = kept.setdefault((record["model"], record["mode"]), {})
        if record["arm"] != "start" and _kept(cfg, record, starts.get((record["model"], record["mode"]))):
            ((name, value),) = record["changes"].items()
            values.setdefault(name, []).append(value)
    return kept

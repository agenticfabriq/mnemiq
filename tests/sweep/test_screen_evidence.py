"""Screen evidence: the file a search's screen is published as, beside the starters, which the sweep guide reads. Its
schema is as strict as a starter's evidence: every number a run's, nothing it does not name, and the conditions
(build, questions, engine, rule, start) beside them."""

from __future__ import annotations

import copy
import json

import pytest

from mnemiq.sweep.config import SweepConfigError
from mnemiq.sweep.screen_evidence import (
    SCREEN_SUFFIX, ScreenEvidence, read_screen_evidence, screen_builds, screen_evidence_path,
)


def _counts(run: int, right: int) -> dict:
    return {"run": run, "valid": True, "cases": 20, "right": right, "strict": right, "wrong": 20 - right - 4,
            "made_up": 0, "declined": 4, "failed": 0, "errors": 0, "ungraded": 0, "unjudged": 0, "median_ms": 900.0,
            "median_rows_ms": 700.0, "prompt_tokens": 1200.0}


def evidence() -> dict:
    """A screen file the schema accepts: one measured mode, one arm, one value the engine refused."""
    return {
        "build": "fixture-2.5-build",
        "published": "2026-12-03",
        "fingerprint": "a" * 64,
        "dataset": {"name": "fixture-questions", "questions": 26, "answerable": 20},
        "tuning": {"cases": 20, "answerable": 14},
        "made_up_measured": True,
        "model_build": {"model": "fixture/model-2.5-awq", "quantization": "awq", "server": "vllm",
                        "server_version": "0.9.0.1", "gpu": "GeForce RTX 4090", "context_window": 28672},
        "engine_build": {"version": "0.1.0.dev0", "commit": "c" * 40, "source_sha": "d" * 64},
        "rule": {"screen_alpha": 0.25, "max_more_wrong": 0, "max_more_made_up": 0, "max_errors": 0, "repeats": 2},
        "start": "defaults",
        "modes_measured": ["instant"],
        "unmeasured_modes": {"thinking": "no_room"},
        "measured": {"instant": {
            "start": [_counts(1, 10), _counts(2, 10)],
            "start_values": {"retrieval_k": "24", "instant.judge": "false"},
            "arms": [{"change": "retrieval_k", "value": "36", "valid": True, "kept": True,
                      "runs": [_counts(1, 13), _counts(2, 13)],
                      "pairs": [{"run": run, "only": 4, "other": 1, "more_wrong": 0, "more_made_up": 0}
                                for run in (1, 2)]}],
            "refused": [{"change": "instant.judge", "value": "true"}],
        }},
        "versions": {"instant": {"": "0123456789ab"}},
    }


def _write(folder, doc: dict, build: str = "fixture-2.5-build"):
    folder.mkdir(exist_ok=True)
    path = folder / f"{build}{SCREEN_SUFFIX}"
    path.write_text(json.dumps(doc, indent=2))
    return path


def test_a_file_round_trips(tmp_path):
    doc = evidence()
    path = _write(tmp_path / "starters", doc)
    assert path == screen_evidence_path("fixture-2.5-build", tmp_path / "starters")
    read = read_screen_evidence("fixture-2.5-build", tmp_path / "starters")
    assert json.loads(read.model_dump_json()) == doc


def _with(change) -> dict:
    doc = copy.deepcopy(evidence())
    change(doc)
    return doc


REFUSED = {
    "an unknown key": lambda d: d.update(extra=1),
    "a looser bound": lambda d: d["rule"].update(max_more_wrong=1),
    "a start other than the defaults": lambda d: d.update(start="profile"),
    "a path-shaped deployment key": lambda d: d["versions"]["instant"].update({"../x": "0123456789ab"}),
    "modes measured that are not the measured ones": lambda d: d.update(modes_measured=["instant", "thinking"]),
    "a mode both measured and unmeasured": lambda d: d["unmeasured_modes"].update(instant="no_room"),
    "no measured mode": lambda d: d.update(modes_measured=[], measured={}, versions={},
                                           unmeasured_modes={"instant": "start_refused"}),
    "deep": lambda d: d["unmeasured_modes"].update(deep="no_room"),
    "an unknown reason a mode is unmeasured": lambda d: d["unmeasured_modes"].update(thinking="tired"),
    "a value that is not a TOML literal": lambda d: d["measured"]["instant"]["arms"][0].update(value="36 ]"),
    "a change that is not a setting's name": lambda d: d["measured"]["instant"]["arms"][0].update(
        change="Retrieval-K"),
    "a change in a mode that is not screened": lambda d: d["measured"]["instant"]["arms"][0].update(
        change="deep.candidates"),
    "a build that climbs out of the folder": lambda d: d.update(build="../x"),
}


@pytest.mark.parametrize("why", REFUSED)
def test_the_schema_refuses(why):
    with pytest.raises(ValueError):
        ScreenEvidence.model_validate_json(json.dumps(_with(REFUSED[why])))


def test_a_file_naming_another_build_is_refused_without_its_input(tmp_path):
    _write(tmp_path / "starters", _with(lambda d: d.update(build="other-build")))
    with pytest.raises(SweepConfigError, match="names build 'other-build'"):
        read_screen_evidence("fixture-2.5-build", tmp_path / "starters")


def test_a_refused_file_says_where_and_why_only(tmp_path):
    _write(tmp_path / "starters", _with(lambda d: d["rule"].update(max_more_wrong=7)))
    with pytest.raises(SweepConfigError) as refused:
        read_screen_evidence("fixture-2.5-build", tmp_path / "starters")
    assert "rule.max_more_wrong" in str(refused.value) and "7" not in str(refused.value)


def test_screen_builds_lists_files_only(tmp_path):
    folder = tmp_path / "starters"
    _write(folder, evidence())
    (folder / "fixture-2.5-build.toml").write_text("")
    (folder / f"linked{SCREEN_SUFFIX}").symlink_to(folder / f"fixture-2.5-build{SCREEN_SUFFIX}")
    (folder / f"a-folder{SCREEN_SUFFIX}").mkdir()
    assert screen_builds(folder) == ["fixture-2.5-build"]


def test_the_doc_names_every_screen_evidence_field():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "docs" / "starters.md").read_text()
    section = text[text.index("## Screen evidence"):]
    assert all(f"`{field}`" in section for field in ScreenEvidence.model_fields)

import fcntl
import json
import os
import stat

import pytest

from mnemiq.feedback.capture import capture_fix, case_id


def _keep(path, id_="fb-1", source="acme", **more):
    capture_fix(id_, "How many claims?", "SELECT count(*) FROM claim", source, str(path), **more)


def test_capture_appends_a_golden_case(tmp_path):
    golden = tmp_path / "evals" / "golden.json"
    _keep(golden)
    case, = json.loads(golden.read_text())
    assert (case["id"], case["question"], case["gold_sql"], case["db_id"]) == (
        "fb-1", "How many claims?", "SELECT count(*) FROM claim", "acme")
    assert case["answerable"] is True and "feedback" in case["tags"]


def test_capture_is_idempotent_and_keeps_the_cases_there(tmp_path):
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps([{"id": "mine", "question": "q", "gold_sql": "SELECT 1"}]))
    _keep(golden)
    _keep(golden)  # same fix twice
    assert [case["id"] for case in json.loads(golden.read_text())] == ["mine", "fb-1"]


def test_one_question_of_two_sources_is_two_cases():
    assert case_id("q", "SELECT 1", "acme") != case_id("q", "SELECT 1", "other")
    assert case_id("q", "SELECT 1", "acme") == case_id("q", "SELECT 1", "acme")


@pytest.mark.parametrize("written", ["{", '{"version": 1, "corrections": []}'], ids=["not JSON", "a corrections file"])
def test_a_file_that_holds_no_list_of_cases_is_left_as_it_is(tmp_path, written):
    golden = tmp_path / "golden.json"
    golden.write_text(written)
    with pytest.raises(ValueError):
        _keep(golden)
    assert golden.read_text() == written


def test_a_case_another_command_adds_meanwhile_is_kept(tmp_path, monkeypatch):
    # Two deployments, each with corrections of its own, may name one file.
    golden = tmp_path / "golden.json"
    real, waited = fcntl.flock, []

    def turn(lock, how):
        if not waited:
            waited.append(True)
            golden.write_text(json.dumps([{"id": "theirs", "question": "q", "gold_sql": "SELECT 1"}]))
        return real(lock, how)

    monkeypatch.setattr(fcntl, "flock", turn)
    _keep(golden)
    assert waited and [case["id"] for case in json.loads(golden.read_text())] == ["theirs", "fb-1"]


def test_a_new_file_is_no_more_open_than_the_corrections_it_is_kept_from(tmp_path):
    corrections, golden = tmp_path / "corrections.json", tmp_path / "eval-cases.json"
    corrections.write_text("{}")
    os.chmod(corrections, 0o600)
    before = os.umask(0o022)
    try:
        _keep(golden, like=str(corrections))
        assert stat.S_IMODE(os.stat(golden).st_mode) == 0o600
        os.chmod(golden, 0o640)  # and once it is there, it is whoever keeps it who says
        _keep(golden, "fb-2", like=str(corrections))
        assert stat.S_IMODE(os.stat(golden).st_mode) == 0o640
    finally:
        os.umask(before)

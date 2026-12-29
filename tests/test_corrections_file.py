"""The file a deployment keeps its corrections in: read whole or refused in a sentence, and never left half written."""

import fcntl
import json
import os
import stat

import pytest

from mnemiq.config import Settings
from mnemiq.feedback import corrections as module
from mnemiq.feedback.corrections import (
    Correction, CorrectionsError, at_odds, changing, corrections_path, load_corrections, same_question, save_corrections,
)


def _one(id_="fb-1", **given) -> Correction:
    return Correction(**{"id": id_, "source_id": "acme", "question": "How many claims?", "sql": "SELECT count(*) FROM claim",
                         "by": "ada", "at": "2026-12-28T16:00:00+00:00", **given})


def test_what_is_saved_is_read_back(tmp_path):
    path = str(tmp_path / "kept" / "corrections.json")
    held = [_one(), _one("fb-2", question="Wie viele Schäden?", state="approved", approved_by="bo",
                         approved_at="2026-12-28T17:00:00+00:00", note="by region")]
    save_corrections(path, held)
    assert load_corrections(path) == held
    assert "Schäden" in open(path, encoding="utf-8").read(), "a person reads this file"
    assert os.listdir(tmp_path / "kept") == ["corrections.json"]


def test_no_file_holds_no_corrections(tmp_path):
    assert load_corrections(str(tmp_path / "corrections.json")) == []


def _file(*corrections, **over) -> dict:
    return {"version": 1, "corrections": [c.model_dump() for c in corrections], **over}


@pytest.mark.parametrize("written,says", [
    ("{", "cannot be read"),
    (json.dumps(_file(_one(), version=2)), "version"),
    (json.dumps({"corrections": []}), "version"),
    (json.dumps({"version": 1, "corrections": [{**_one().model_dump(), "aproved": True}]}), "corrections.0.aproved"),
    (json.dumps({"version": 1, "corrections": [{**_one().model_dump(), "state": "live"}]}), "corrections.0.state"),
    (json.dumps(_file(_one(), _one("fb-2"), _one())), "fb-1 more than once"),
    ("[]", "the file"),
], ids=["not JSON", "a later version", "no version", "a field misspelled", "no such state", "one id twice", "a list"])
def test_a_file_that_cannot_be_read_as_written_is_refused_in_a_sentence(tmp_path, written, says):
    path = tmp_path / "corrections.json"
    path.write_text(written)
    with pytest.raises(CorrectionsError) as refused:
        load_corrections(str(path))
    assert says in str(refused.value) and str(path) in str(refused.value)
    assert "\n" not in str(refused.value)


def test_a_write_cut_short_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    path = str(tmp_path / "corrections.json")
    save_corrections(path, [_one()])

    def full(*_args):
        raise OSError("no space left on device")

    monkeypatch.setattr(module.os, "replace", full)
    with pytest.raises(OSError):
        save_corrections(path, [_one(), _one("fb-2")])
    assert [c.id for c in load_corrections(path)] == ["fb-1"]
    assert os.listdir(tmp_path) == ["corrections.json"]


def test_one_change_is_made_at_a_time(tmp_path):
    path = str(tmp_path / "new" / "corrections.json")
    with changing(path) as held:
        assert held == []
        with open(f"{path}.lock") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_corrections(path, [_one()])
    with changing(path) as held:
        assert [c.id for c in held] == ["fb-1"], "read once it is held, not before"


def test_whoever_may_change_the_file_may_take_a_turn(tmp_path):
    path = str(tmp_path / "corrections.json")
    save_corrections(path, [_one()])
    os.chmod(path, 0o660)
    before = os.umask(0o077)  # its owner's own files are private, and this one was opened to a group
    try:
        with changing(path):
            pass
    finally:
        os.umask(before)
    assert stat.S_IMODE(os.stat(f"{path}.lock").st_mode) == 0o660


@pytest.mark.parametrize("link", [os.symlink, os.link], ids=["a symbolic link", "a hard link"])
def test_a_lock_file_that_is_another_file_is_refused_and_that_file_left_alone(tmp_path, link):
    path, theirs = str(tmp_path / "corrections.json"), tmp_path / "private"
    save_corrections(path, [_one()])
    os.chmod(path, 0o666)
    theirs.touch(mode=0o600)
    link(theirs, f"{path}.lock")
    with pytest.raises(OSError), changing(path):
        pass
    assert stat.S_IMODE(os.stat(theirs).st_mode) == 0o600


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write any file")
def test_a_lock_file_this_account_may_only_read_still_gives_a_turn(tmp_path):
    path = str(tmp_path / "corrections.json")
    save_corrections(path, [_one()])
    (tmp_path / "corrections.json.lock").touch(mode=0o444)
    with changing(path) as held:
        assert [c.id for c in held] == ["fb-1"]


def test_a_new_file_is_made_for_whoever_this_account_makes_files_for(tmp_path):
    path = str(tmp_path / "corrections.json")
    before = os.umask(0o027)
    try:
        save_corrections(path, [_one()])
    finally:
        os.umask(before)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640


def test_a_file_elsewhere_is_written_where_it_is(tmp_path):
    (tmp_path / "shared").mkdir()
    kept, path = tmp_path / "shared" / "kept.json", tmp_path / "corrections.json"
    save_corrections(str(kept), [])
    path.symlink_to(kept)
    save_corrections(str(path), [_one()])
    assert path.is_symlink() and [c.id for c in load_corrections(str(kept))] == ["fb-1"]
    with changing(str(path)):  # and whoever changes it by another path takes the same turn
        with open(f"{kept}.lock") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_nor_does_the_group_that_may(tmp_path, monkeypatch):
    path = str(tmp_path / "corrections.json")
    save_corrections(path, [_one()])
    others = [group for group in os.getgroups() if group != os.stat(path).st_gid]
    if not others:
        pytest.skip("this account is in one group")
    os.chown(path, -1, others[0])
    with changing(path):
        save_corrections(path, [_one(), _one("fb-2")])
    assert os.stat(path).st_gid == others[0] == os.stat(f"{path}.lock").st_gid


def test_a_file_of_a_group_this_account_cannot_give_to_is_left_as_it_was(tmp_path, monkeypatch):
    path = str(tmp_path / "corrections.json")
    save_corrections(path, [_one()])
    before = os.stat(path).st_ino

    def refused(*_args):
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr(module.os, "fchown", refused)
    monkeypatch.setattr(module.os, "stat", _in_group(os.stat, path, 987654))
    with pytest.raises(PermissionError):
        save_corrections(path, [])
    umask = os.umask(0o077)
    try:
        with changing(path):  # the lock holds nothing, so it is opened to whoever it can be
            pass
    finally:
        os.umask(umask)
    monkeypatch.undo()
    assert stat.S_IMODE(os.stat(f"{path}.lock").st_mode) == stat.S_IMODE(os.stat(path).st_mode)
    os.unlink(f"{path}.lock")
    assert os.stat(path).st_ino == before and len(load_corrections(path)) == 1
    assert os.listdir(tmp_path) == ["corrections.json"]


def _in_group(stat_, path: str, group: int):
    """`os.stat`, but for `path`, which is another group's."""
    import types

    def stat_of(asked, *args, **kwargs):
        real = stat_(asked, *args, **kwargs)
        if str(asked) != os.path.realpath(path):
            return real
        return types.SimpleNamespace(st_mode=real.st_mode, st_gid=group, st_ino=real.st_ino)

    return stat_of


def test_who_may_read_the_file_does_not_change_when_it_is_written_again(tmp_path):
    path = str(tmp_path / "corrections.json")
    save_corrections(path, [_one()])
    os.chmod(path, 0o640)
    save_corrections(path, [_one(), _one("fb-2")])
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o640


def test_the_file_is_beside_the_store_unless_the_deployment_says_where(tmp_path):
    store = str(tmp_path / "kept" / "store.duckdb")
    assert corrections_path(Settings(store_path=store)) == str(tmp_path / "kept" / "corrections.json")
    assert corrections_path(Settings(store_path="store.duckdb")) == os.path.join(".", "corrections.json")
    assert corrections_path(Settings(store_path=store, corrections_path="/etc/mnemiq/fixes.json")) == "/etc/mnemiq/fixes.json"


@pytest.mark.parametrize("other,same", [
    ("how many  claims", True), (" How many claims ?", True), ("HOW MANY CLAIMS!", True),
    ("How many open claims?", False), ("How many claims? By region?", False),
])
def test_one_question_is_one_however_it_is_typed(other, same):
    assert same_question("How many claims?", other) is same


def test_two_approved_answers_to_one_question_are_at_odds():
    mine = _one("fb-1", question="How many claims?")
    others = [mine, _one("fb-2", question="how many claims", state="approved"), _one("fb-3", state="waiting"),
              _one("fb-4", state="retired"), _one("fb-5", state="approved", source_id="other"),
              _one("fb-6", state="approved", question="How many people?")]
    assert at_odds(mine, others) == ["fb-2"]
    assert at_odds(others[1], others) == [], "nor with itself, approved"


def test_readers_do_not_wait_for_each_other_and_a_writer_waits_for_them(tmp_path):
    import fcntl

    from mnemiq.feedback.corrections import kept_as_it_is

    path = str(tmp_path / "corrections.json")
    save_corrections(path, [])
    with kept_as_it_is(path) as one, kept_as_it_is(path) as other:
        assert one == other == []
        with open(f"{path}.lock") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(f"{path}.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a folder whatever its mode")
def test_a_folder_that_is_not_there_and_may_not_be_made_holds_none(tmp_path):
    from mnemiq.feedback.corrections import kept_as_it_is

    tmp_path.chmod(0o555)
    try:
        with kept_as_it_is(str(tmp_path / "missing" / "corrections.json")) as held:
            assert held == []
    finally:
        tmp_path.chmod(0o755)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a folder whatever its mode")
def test_a_writer_refused_is_told_where(tmp_path):
    from mnemiq.feedback.corrections import changing

    tmp_path.chmod(0o555)
    try:
        with pytest.raises(OSError, match="Permission denied.*missing"), changing(str(tmp_path / "missing" / "corrections.json")):
            pass
    finally:
        tmp_path.chmod(0o755)
    (tmp_path / "a-file").write_text("")
    with pytest.raises(OSError) as no_folder, changing(str(tmp_path / "a-file" / "corrections.json")):
        pass
    assert no_folder.value.__cause__ is not no_folder.value

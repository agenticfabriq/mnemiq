import json

from mnemiq.feedback.capture import capture_fix


def test_capture_appends_a_golden_case(tmp_path):
    g = str(tmp_path / "evals" / "golden.json")
    cid = capture_fix("How many claims?", "SELECT count(*) FROM claim", "acme", g)
    golden = json.load(open(g))
    assert golden[0]["id"] == cid and golden[0]["question"] == "How many claims?"
    assert golden[0]["gold_sql"] == "SELECT count(*) FROM claim" and golden[0]["db_id"] == "acme"
    assert golden[0]["answerable"] is True and "feedback" in golden[0]["tags"]


def test_capture_is_idempotent_and_keeps_the_cases_there(tmp_path):
    g = tmp_path / "golden.json"
    g.write_text(json.dumps([{"id": "mine", "question": "q", "gold_sql": "SELECT 1"}]))
    first = capture_fix("q", "SELECT 1", "acme", str(g))
    assert capture_fix("q", "SELECT 1", "acme", str(g)) == first  # same fix twice
    assert [case["id"] for case in json.load(open(g))] == ["mine", first]


def test_one_question_of_two_sources_is_two_cases(tmp_path):
    g = str(tmp_path / "golden.json")
    assert capture_fix("q", "SELECT 1", "acme", g) != capture_fix("q", "SELECT 1", "other", g)

"""A correction is held to the checks a question's own SQL is, and what is kept of it is what they read, not what a
person said it reads."""

import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.contract import Job
from mnemiq.enrichment.pipeline import enrich_structural
from mnemiq.feedback.check import Checked, Failed, check_correction

ACME = """
CREATE TABLE region (region_id INTEGER PRIMARY KEY, label TEXT);
CREATE TABLE person (person_id INTEGER PRIMARY KEY, name TEXT, city TEXT, region_id INTEGER REFERENCES region(region_id));
CREATE TABLE claim (claim_id INTEGER PRIMARY KEY, person_id INTEGER REFERENCES person(person_id), amount INTEGER);
CREATE VIEW open_claim AS SELECT claim_id, amount FROM claim WHERE amount > 0;
INSERT INTO region VALUES (1, 'North'), (2, 'South');
INSERT INTO person VALUES (1, 'Ada Example', 'Paris', 1), (2, 'Bo Example', 'Lima', 2);
INSERT INTO claim VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30);
"""


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "acme.sqlite"
    con = sqlite3.connect(path)
    con.executescript(ACME)
    con.commit()
    con.close()
    adapter = SQLiteAdapter(str(path))
    snapshot = enrich_structural(adapter, "acme")
    return adapter, snapshot.model_copy(update={"columns": [
        c.model_copy(update={"pii_level": "pii"}) if c.id == "person.name" else c for c in snapshot.columns]})


def _check(source, sql, **over):
    adapter, snapshot = source
    return check_correction(sql, over.get("snapshot", snapshot), over.get("adapter", adapter))


def test_one_that_passes_gives_its_plan_and_the_tables_it_reads(source):
    checked = _check(source, "select sum(amount) from claim join person using (person_id) where city = 'Paris'  -- mine")
    assert isinstance(checked, Checked)
    assert "-- mine" not in checked.sql and checked.sql.startswith("SELECT"), "the plan, not what was typed"
    assert sorted(checked.tables) == ["claim", "person"]
    assert source[0].execute(checked.sql) == [(30,)], "the plan is the statement"
    assert _check(source, checked.sql) == checked, "checked again, it is the same"


@pytest.mark.parametrize("sql,says", [
    ("SELECT colour FROM claim", "colour"),
    ("SELECT count(*) FROM invoice", "invoice"),
    ("DELETE FROM claim", ""),
    ("SELECT count(*) FROM claim; SELECT 1", ""),
    ("SELECT sum(r.region_id) FROM region r JOIN person p USING (region_id) JOIN claim c USING (person_id)", ""),
    ("SELECT amount FROM claim WHERE amount > 1000", "no row"),
], ids=["no such column", "no such table", "a write", "two statements", "a sum a join has multiplied", "no row"])
def test_one_that_does_not_says_why(source, sql, says):
    failed = _check(source, sql)
    assert isinstance(failed, Failed)
    assert failed.reason and says in failed.reason


def test_a_table_the_snapshot_does_not_hold_is_named_to_a_person_who_may_read_everything(source):
    # The refusal's own words are the model's: that it may not query the table, and to use the ones it was given.
    failed = _check(source, "WITH c AS (SELECT * FROM claim) SELECT count(*) FROM c JOIN invoice i ON i.id = c.claim_id")
    assert isinstance(failed, Failed)
    assert "invoice" in failed.reason and "mnemiq enrich" in failed.reason
    assert "may not" not in failed.reason and "'c'" not in failed.reason


def test_why_the_source_would_not_run_it_is_said_without_its_words(source, monkeypatch):
    from mnemiq.feedback import check as module
    from mnemiq.execute.runner import ExecutionError

    def refuses(*_args, **_kwargs):
        raise ExecutionError("The source rejected this query.", source_detail="host=db.internal password=hunter2")

    monkeypatch.setattr(module, "run", refuses)
    assert _check(source, "SELECT count(*) FROM claim") == Failed("The source rejected this query.")


@pytest.mark.parametrize("where,personal", [
    ("name = 'Ada Example'", True),
    ("lower(name) = 'ada example'", True),
    ("name IN ('Ada Example', 'Bo Example')", True),
    ("name LIKE 'Ada%'", True),
    ("instr(name, 'Ada')", True),
    ("city = 'Paris'", False),
    ("city = 'Paris' AND name IS NOT NULL", False),
    ("instr(city, 'Par') AND name IS NOT NULL", False),
    ("person_id = 1", False),
])
def test_it_says_where_a_personal_column_is_compared_with_a_value(source, where, personal):
    checked = _check(source, f"SELECT count(*) FROM person WHERE {where}")
    assert isinstance(checked, Checked), checked
    assert checked.personal is personal


@pytest.mark.parametrize("sql,personal", [
    ("SELECT count(*) FROM (SELECT name AS who FROM person) p WHERE who = 'Ada Example'", True),
    ("WITH p AS (SELECT upper(name) AS who FROM person), q AS (SELECT who AS it FROM p) "
     "SELECT count(*) FROM q WHERE it = 'ADA EXAMPLE'", True),
    ("SELECT sum(CASE WHEN name = 'Ada Example' THEN 1 ELSE 0 END) FROM person", True),
    ("SELECT count(name) FROM person", False),
    ("SELECT name || ', ' || city FROM person", False),
    ("WITH n AS (SELECT city, count(*) AS people FROM person GROUP BY city) SELECT city FROM n WHERE people > 0", False),
])
def test_by_another_name_as_well(source, sql, personal):
    checked = _check(source, sql)
    assert isinstance(checked, Checked), checked
    assert checked.personal is personal


def test_a_table_profiled_from_its_statistics_is_not_read(source):
    adapter, snapshot = source
    estimated = snapshot.model_copy(update={"jobs": [
        *(j for j in snapshot.jobs if j.id != "profile:claim"),
        Job(id="profile:claim", source_id="acme", kind="profile", status="done", detail="estimated")]})
    # No row answers this, which only a run would find.
    empty = "SELECT amount FROM claim WHERE amount > 1000"
    assert isinstance(_check(source, empty, snapshot=estimated), Checked)
    assert isinstance(_check(source, "SELECT count(*) FROM person WHERE city = 'Oslo' HAVING count(*) > 5",
                             snapshot=estimated), Failed), "a table read in full still is"

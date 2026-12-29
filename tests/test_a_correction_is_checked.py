"""A correction is held to the checks a question's own SQL is, and what is kept of it is what they read, not what a
person said it reads."""

import sqlite3

import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter
from mnemiq.contract import Job
from mnemiq.enrichment.pipeline import enrich_structural
from mnemiq.feedback.check import Checked, Failed, check_correction
from mnemiq.feedback.personal import may_name_a_person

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
    assert _check(source, checked.gold) == checked, "checked again, it is the same"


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


@pytest.mark.parametrize("typed", ["{};", "{};;", ";{}"])
def test_the_limit_a_person_wrote_is_kept_whatever_semicolons_stand_about_it(source, typed):
    checked = _check(source, typed.format("SELECT claim_id FROM claim LIMIT 1200"))
    assert isinstance(checked, Checked) and checked.gold.endswith("LIMIT 1200"), checked


def test_a_value_its_column_does_not_hold_is_said(source, tmp_path):
    # It runs, and an aggregate over no row is a row, so nothing else would say that the value is misspelled.
    from mnemiq.semantic.values import ValueIndex, harvest_values, keyed_by_values, save_with_values
    from mnemiq.store.bootstrap import init_store

    adapter, snapshot = source
    rows = harvest_values(adapter, snapshot)
    snapshot = keyed_by_values(snapshot, rows)
    con = init_store(str(tmp_path / "store.duckdb"))
    save_with_values(con, snapshot, rows)
    values = ValueIndex(con, source_id="acme").at(snapshot.value_index_digest)
    sql = "SELECT count(*) FROM person WHERE city = '{}'"
    assert isinstance(check_correction(sql.format("Paris"), snapshot, adapter, values=values), Checked)
    failed = check_correction(sql.format("Pariss"), snapshot, adapter, values=values)
    assert isinstance(failed, Failed) and "city" in failed.reason


def test_a_table_the_snapshot_does_not_hold_is_named_to_a_person_who_may_read_everything(source):
    # The refusal's own words are the model's: that it may not query the table, and to use the ones it was given.
    failed = _check(source, "WITH c AS (SELECT * FROM claim) SELECT count(*) FROM c JOIN invoice i ON i.id = c.claim_id")
    assert isinstance(failed, Failed)
    assert "invoice" in failed.reason and "mnemiq enrich" in failed.reason
    assert "may not" not in failed.reason and "holds no invoice:" in failed.reason, "nor the name the statement gives"


def test_why_the_source_would_not_run_it_is_said_without_its_words(source, monkeypatch):
    from mnemiq.feedback import check as module
    from mnemiq.execute.runner import ExecutionError

    def refuses(*_args, **_kwargs):
        raise ExecutionError("The source rejected this query.", source_detail="host=db.internal password=hunter2")

    monkeypatch.setattr(module, "run", refuses)
    assert _check(source, "SELECT count(*) FROM claim") == Failed("The source rejected this query.")


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM person WHERE name = 'Ada Example'",
    "SELECT count(*) FROM person WHERE instr(name, 'Ada')",
    "SELECT count(*) FROM person WHERE CASE WHEN city = 'Oslo' THEN NULL ELSE 'Ada Example' END = name",
    "SELECT count(*) FROM person WHERE name IN (SELECT 'Ada Example' FROM region WHERE region_id = 1)",
    "SELECT count(CASE WHEN name = 'Ada Example' THEN 1 END) FROM person",
    "SELECT count(nullif(name, 'Ada Example')) FROM person",
    "SELECT 'Ada Example' AS who, count(*) FROM person WHERE name = who",
    "SELECT 'Ada Example' AS n, city FROM person ORDER BY name = n",
    "WITH p AS (SELECT upper(name) AS who FROM person), q AS (SELECT who AS it FROM p) "
    "SELECT count(*) FROM q WHERE it = 'ADA EXAMPLE'",
    "WITH x(n) AS (SELECT name FROM person) SELECT count(*) FROM x WHERE n = 'Ada Example'",
    "WITH p AS (SELECT city AS c FROM person UNION SELECT name FROM person) SELECT count(*) FROM p WHERE c = 'Ada Example'",
    "SELECT count(*) FROM (SELECT name FROM person INTERSECT SELECT 'Ada Example') q",
    "SELECT count(*) FROM person JOIN ((SELECT 'Ada Example' AS n)) AS x ON name = n",
    "SELECT count(*) FROM person JOIN (SELECT 'Ada Example' AS name) x USING (name)",
    "SELECT count(*) FROM person NATURAL JOIN (SELECT 'Ada Example' AS name) x",
    # Not a comparison, and asked about all the same: which value meets which column is not followed.
    "SELECT name FROM person WHERE city = 'Paris'",
    "SELECT name FROM person ORDER BY 'Ada Example'",
    "SELECT name || ', ' || city FROM person",
    "SELECT city, count(name) FROM person GROUP BY city HAVING count(*) > 0",
])
def test_sql_naming_a_personal_column_and_holding_a_value_may_name_a_person(source, sql):
    checked = _check(source, sql)
    assert isinstance(checked, Checked), checked
    assert checked.personal is True


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM person WHERE city = 'Paris'",
    "SELECT count(name) FROM person",
    "SELECT name, city FROM person ORDER BY 1, 2 LIMIT 5 OFFSET 1",
    "SELECT name, count(*) FROM person JOIN claim USING (person_id) GROUP BY 1",
])
def test_sql_that_does_one_or_neither_does_not(source, sql):
    checked = _check(source, sql)
    assert isinstance(checked, Checked), checked
    assert checked.personal is False


def test_every_level_the_snapshot_holds_may_be_read_here(source):
    # One no list of levels names included, and it is personal as any other.
    adapter, snapshot = source
    marked = snapshot.model_copy(update={"columns": [
        c.model_copy(update={"dimension_pii_levels": ["pci"]}) if c.id == "person.city" else c for c in snapshot.columns]})
    for sql, personal in (("SELECT count(city) FROM person", False), ("SELECT count(*) FROM person WHERE city = 'Paris'", True)):
        checked = _check(source, sql, snapshot=marked)
        assert isinstance(checked, Checked) and checked.personal is personal, sql


def test_a_column_is_personal_in_its_own_table_alone(source):
    adapter, snapshot = source
    marked = snapshot.model_copy(update={"columns": [
        c.model_copy(update={"pii_level": "phi"}) if c.id == "person.region_id" else c for c in snapshot.columns]})
    assert _check(source, "SELECT label FROM region WHERE region_id = 1", snapshot=marked).personal is False
    assert _check(source, "SELECT city FROM person WHERE region_id = 1", snapshot=marked).personal is True


# Shapes SQLite does not take, asked of the reading itself.
@pytest.mark.parametrize("sql,dialect,personal", [
    ("SELECT count(*) FROM person AS p(a, who, c, d) WHERE who = 'Ada Example'", "duckdb", True),
    ("SELECT count(*) FROM person NATURAL JOIN (SELECT 'Ada Example' AS n) x", "duckdb", True),
    ("SELECT count(*) FROM person WHERE \"Name\" = 'Ada Example'", "postgres", True),
    ("SELECT count(*) FROM person WHERE name = N'Ada Example'", "oracle", True),
    ("SELECT count(*) FROM person WHERE name = '___'", "duckdb", True),
    ("SELECT json_extract(name, '$.Ada') FROM person", "duckdb", True),
    ("SELECT name -> 'Ada' FROM person", "postgres", True),
    ("SELECT name * 1.5 FROM person", "duckdb", True),
    ("SELECT count(*) FROM person p WHERE city = 'Paris'", "duckdb", False),
    ("SELECT name FROM person FETCH FIRST 5 ROWS ONLY", "oracle", False),
])
def test_and_in_what_other_sources_take(sql, dialect, personal):
    assert may_name_a_person(sql, dialect, {"name"}) is personal
    assert may_name_a_person(sql, dialect, set()) is False, "none of them personal"


@pytest.mark.parametrize("sql,refused", [
    ("SELECT count(*) FROM person WHERE CAST(person AS VARCHAR) LIKE '%Ada%'", "Name the columns you need explicitly"),
    ("SELECT count(*) FROM (SELECT * FROM person) p(a, b) WHERE b = 'Ada Example'", "renames a `*` by position"),
    ("SELECT count(*) FROM (SELECT COLUMNS('n.*') FROM person) p(b) WHERE b = 'Ada Example'", "renames a `*` by position"),
    ("SELECT count(*) FROM (FROM person) p(a, b) WHERE b = 'Ada Example'", "renames a `*` by position"),
    ("SELECT count(*) FROM query_table('person') p(a, b) WHERE b = 'Ada Example'", "renames what it reads by position"),
])
def test_reading_a_column_without_naming_it_is_refused(tmp_path, sql, refused):
    # DuckDB's own ways to read a whole row or a table's every column. The reading rests on the decider for these.
    import duckdb

    from mnemiq.adapters.duckdb import DuckDBAdapter

    path = str(tmp_path / "acme.duckdb")
    con = duckdb.connect(path)
    con.execute("CREATE TABLE person (person_id INTEGER, name VARCHAR); INSERT INTO person VALUES (1, 'Ada Example')")
    con.close()
    adapter = DuckDBAdapter.duckdb(path)
    snapshot = enrich_structural(adapter, "acme")
    snapshot = snapshot.model_copy(update={"columns": [
        c.model_copy(update={"pii_level": "pii"}) if c.name == "name" else c for c in snapshot.columns]})
    checked = check_correction(sql, snapshot, adapter)
    assert isinstance(checked, Failed) and refused in checked.reason, checked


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


def test_nor_is_its_row_asked_for_to_see_whether_the_source_answers(source):
    from mnemiq.feedback.check import source_answers

    adapter, snapshot = source

    class Reads:
        """The source, and the statements sent to it; it answers none of them where it is `down`."""

        def __init__(self, down=False):
            self.sent, self.down = [], down

        def __getattr__(self, name):
            return getattr(adapter, name)

        def execute_arrow(self, sql, **how):
            self.sent.append(sql)
            if self.down:
                raise OSError("no such host")
            return adapter.execute_arrow(sql, **how)

    def profiled(*tables):
        jobs = [Job(id=f"profile:{t}", source_id="acme", kind="profile", status="done", detail="estimated") for t in tables]
        return snapshot.model_copy(update={"jobs": [j for j in snapshot.jobs if j.kind != "profile"] + jobs})

    reads = Reads()
    assert source_answers(profiled("claim"), reads) and len(reads.sent) == 1 and "person" in reads.sent[0]
    every = {b.object_id for b in snapshot.source_bindings}
    down = Reads(down=True)
    assert source_answers(profiled(*every), down) and down.sent == [], "with none it may read, the check's own word stands"
    assert not source_answers(profiled(), down) and down.sent


def test_two_checks_at_once_quote_nothing_and_leave_the_log_on():
    """The benchmark builders lay examples in threads: the one done first must not turn the other's log on, nor the one done
    last leave it off."""
    import logging

    from mnemiq.feedback.check import unquoted

    log = logging.getLogger("mnemiq.sql.prove")
    first, second = unquoted(), unquoted()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert not log.isEnabledFor(logging.CRITICAL), "the second is still checking"
    second.__exit__(None, None, None)
    assert log.isEnabledFor(logging.WARNING)


def test_a_builder_with_nothing_to_check_leaves_the_log_alone(source, monkeypatch):
    from types import SimpleNamespace

    from mnemiq.feedback import commands

    adapter, snapshot = source
    monkeypatch.setattr(commands, "unquoted", lambda: pytest.fail("nothing was checked"))
    settings = SimpleNamespace(superset_mode=False, local_only=False)
    made = commands.supplied(settings, snapshot, adapter, records=[], corrections=[], harvested=list)
    assert made.columns == snapshot.columns and made.examples == made.corrections == []

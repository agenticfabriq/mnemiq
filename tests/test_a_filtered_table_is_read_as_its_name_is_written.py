"""The policy's derived table over a filtered table reads the table the statement names, its name as written, and each
column by the name the table stores it under.

On PostgreSQL a quoted name keeps its case and a bare one is folded to lower case, so `"Claim"` and `claim` are two
tables. The derived table a row filter puts in a table's place, and the filtered copy a keyed UPDATE or DELETE reads,
name the table as the statement wrote it, quotes kept, never rebuilt from its key, which has lost them: rebuilt, the
derived table over `"Claim"` read `Claim`, which PostgreSQL reads as claim, so another table was read under "Claim"'s
filter where one exists, and the statement failed where none does. DuckDB folds every name, quoted or not, and keeps
the quotes as written too; Oracle's derived table already reads the table exactly as written.

Columns likewise: the derived table and the filtered copy project each granted column, and name each masked one, as
the table stores it, quoted where the engine reads the bare word as another name. On PostgreSQL a column stored as
"Secret" was projected as the bare word, its case twin secret: where secret exists, the derived table read it,
granted or not, and the statement's own "Secret" was no column of the derived table, so the read failed.

The check of the text that runs (`as_sent.outside_the_rewrite`) holds a derived table to it: it is the policy's only
where the engine reads its table as the narrowed one, so a derived table over `Claim` is not the rewrite of `"Claim"`
on PostgreSQL, and only where each column it projects is read as one the grant lists for that table. The cases that
run their statements run them on the PostgreSQL server MNEMIQ_TEST_PG_KEYS_DSN names, in temporary tables; without it
they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest
import sqlglot
from sqlglot import exp

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.as_sent import outside_the_rewrite
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.rls import Narrowing
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal
from tests.pg_server import server_dsn

# Tables spelled as each engine stores them: "Claim" quoted, as created; Oracle's other names upper case.
SCHEMA = {"Claim": {"id", "x"}, "sink": {"id", "x"}}
ORACLE_SCHEMA = {"Claim": {"ID", "X"}, "SINK": {"ID", "X"}}
FILTER = "id > 1"


def _policy(schema, filters=None):
    return AccessPolicy(row_filters=filters or {"Claim": FILTER}, policy_schema={t: set(c) for t, c in schema.items()})


def _read(sql, engine, schema=SCHEMA, filters=None):
    return decide(sql, {t: set(c) for t, c in schema.items()}, dialect=engine, target=engine,
                  policy=_policy(schema, filters))


def _write(sql, engine, schema=SCHEMA, filters=None):
    grants = GrantSet(frozenset(schema), writable=frozenset(schema))
    return decide_write(sql, {t: set(c) for t, c in schema.items()}, grants, policy=_policy(schema, filters),
                        dialect=engine, target=engine, writes_enabled=True)


def _read_tables(text, engine):
    """Each table the text that runs reads inside a derived table or a WITH query: what the policy's rewrite reads."""
    tree = sqlglot.parse_one(text, read=engine)
    return [table for table in tree.find_all(exp.Table)
            if table.find_ancestor(exp.Subquery, exp.CTE) is not None and table.name.lower() == "claim"]


def _as_sent(table: exp.Table):
    return [(part.name, bool(part.args.get("quoted"))) for part in table.parts]


# --- the text sent, by engine ----------------------------------------------------------------------------------------

READS = {
    "postgres": ['SELECT x FROM "Claim"', 'SELECT c.x FROM "Claim" AS c WHERE c.id > 0',
                 'SELECT s.x FROM sink s WHERE s.id IN (SELECT id FROM "Claim")'],
    "duckdb": ['SELECT x FROM "Claim"', 'SELECT c.x FROM "Claim" AS c WHERE c.id > 0',
               'SELECT s.x FROM sink s WHERE s.id IN (SELECT id FROM "Claim")'],
    "oracle": ['SELECT X FROM "Claim"', 'SELECT c.X FROM "Claim" c WHERE c.ID > 0',
               'SELECT s.X FROM SINK s WHERE s.ID IN (SELECT ID FROM "Claim")'],
}


@pytest.mark.parametrize("engine,sql", [(engine, sql) for engine, sqls in READS.items() for sql in sqls])
def test_a_read_of_a_quoted_filtered_table_reads_it_quoted(engine, sql):
    schema = ORACLE_SCHEMA if engine == "oracle" else SCHEMA
    verdict = _read(sql, engine, schema, {"Claim": FILTER.upper() if engine == "oracle" else FILTER})
    assert isinstance(verdict, Approved), verdict
    read = _read_tables(verdict.target_sql, engine)
    assert [_as_sent(table) for table in read] == [[("Claim", True)]], verdict.target_sql


@pytest.mark.parametrize("engine", ["postgres", "duckdb", "oracle"])
def test_an_insert_reading_a_quoted_filtered_table_reads_it_quoted(engine):
    oracle = engine == "oracle"
    sql = ('INSERT INTO SINK (ID, X) SELECT ID, X FROM "Claim"' if oracle
           else 'INSERT INTO sink (id, x) SELECT id, x FROM "Claim"')
    verdict = _write(sql, engine, ORACLE_SCHEMA if oracle else SCHEMA, {"Claim": "ID > 1" if oracle else FILTER})
    assert isinstance(verdict, ApprovedWrite), verdict
    read = _read_tables(verdict.target_sql, engine)
    assert [_as_sent(table) for table in read] == [[("Claim", True)]], verdict.target_sql


@pytest.mark.parametrize("sql", ["""UPDATE "Claim" SET x = 'u' WHERE id = 2 RETURNING id, x""",
                                 'DELETE FROM "Claim" WHERE id = 3 RETURNING id'])
def test_a_keyed_write_s_filtered_copy_reads_its_quoted_target_quoted(sql):
    """On PostgreSQL, where a filtered UPDATE or DELETE is keyed to the rows its filter admits."""
    verdict = _write(sql, "postgres")
    assert isinstance(verdict, ApprovedWrite), verdict
    copy = sqlglot.parse_one(verdict.target_sql, read="postgres").find(exp.CTE)
    assert copy.alias == "mnemiq_fence", verdict.target_sql
    assert [_as_sent(table) for table in copy.find_all(exp.Table)] == [[("Claim", True)]], verdict.target_sql


@pytest.mark.parametrize("engine", ["postgres", "duckdb"])
def test_a_bare_name_stays_bare(engine):
    """Only a name written quoted is sent quoted: the derived table over a bare `claim` reads `claim`."""
    schema = {"claim": {"id", "x"}}
    verdict = _read("SELECT x FROM claim", engine, schema, {"claim": FILTER})
    assert isinstance(verdict, Approved), verdict
    assert [_as_sent(table) for table in _read_tables(verdict.target_sql, engine)] == [[("claim", False)]]


@pytest.mark.parametrize("engine", ["postgres", "duckdb"])
def test_a_quoted_name_holding_a_dot_is_read_as_one_name(engine):
    """A single source keys a table by its name alone, dots and all: the derived table reads that one name, never a
    table `2026` of a schema `sales`."""
    schema = {"sales.2026": {"id", "x"}}
    verdict = _read('SELECT x FROM "sales.2026"', engine, schema, {"sales.2026": FILTER})
    assert isinstance(verdict, Approved), verdict
    inner = [table for table in sqlglot.parse_one(verdict.target_sql, read=engine).find_all(exp.Table)
             if table.find_ancestor(exp.Subquery) is not None]
    assert [_as_sent(table) for table in inner] == [[("sales.2026", True)]], verdict.target_sql


# --- the check of the text that runs ---------------------------------------------------------------------------------

PLACEHOLDER = "mnemiq_row_filter_0123456789abcdef"
NARROWED = [Narrowing("Claim", rows=True, columns=False)]
POLICY = _policy(SCHEMA)


def _derived(name, engine):
    if engine == "oracle":
        return (f"SELECT c.ID FROM (SELECT MNEMIQ_SOURCE.ID, MNEMIQ_SOURCE.X FROM {name} MNEMIQ_SOURCE WHERE "
                f"{PLACEHOLDER} AND ROWNUM > 0) c")
    return (f"SELECT c.id FROM (SELECT mnemiq_source.id, mnemiq_source.x FROM {name} AS mnemiq_source WHERE "
            f"{PLACEHOLDER} OFFSET 0) AS c")


def _keyed(name):
    return ("WITH mnemiq_fence AS MATERIALIZED (SELECT mnemiq_source.tableoid AS mnemiq_row_oid, mnemiq_source.ctid AS "
            f"mnemiq_row_key, mnemiq_source.id, mnemiq_source.x FROM {name} AS mnemiq_source WHERE {PLACEHOLDER}), "
            'mnemiq_keys AS MATERIALIZED (SELECT "Claim".mnemiq_row_oid, "Claim".mnemiq_row_key FROM mnemiq_fence AS '
            '"Claim" WHERE id = 2) UPDATE "Claim" SET x = \'u\' WHERE (SELECT COUNT(*) FROM mnemiq_keys) >= 0 AND '
            '("Claim".tableoid, "Claim".ctid) IN (SELECT mnemiq_keys.mnemiq_row_oid, mnemiq_keys.mnemiq_row_key FROM '
            "mnemiq_keys)")


@pytest.mark.parametrize("engine", ["postgres", "duckdb", "oracle"])
def test_the_derived_table_over_the_quoted_table_is_the_policy_s_read(engine):
    assert outside_the_rewrite(_derived('"Claim"', engine), engine, POLICY, NARROWED) is None


@pytest.mark.parametrize("engine,name", [("postgres", "Claim"), ("postgres", "claim"), ("postgres", '"claim"'),
                                         ("postgres", '"CLAIM"'), ("oracle", "Claim"), ("oracle", '"CLAIM"')])
def test_a_derived_table_over_a_name_the_engine_reads_as_another_table_is_refused(engine, name):
    """On PostgreSQL the bare `Claim` is the table claim; on Oracle it is CLAIM."""
    refused = outside_the_rewrite(_derived(name, engine), engine, POLICY, NARROWED)
    assert isinstance(refused, Refusal) and refused.subject == "Claim", refused


def test_a_derived_table_over_a_bare_name_the_engine_may_read_another_way_is_refused():
    """On Oracle a bare name holding a letter whose fold was not measured is read as no known table; quoted, it is."""
    name = "ᾀ"  # a Greek letter whose upper case is two characters
    policy = _policy({name: {"ID", "X"}}, {name: "ID > 1"})
    narrowed = [Narrowing(name, rows=True, columns=False)]
    assert outside_the_rewrite(_derived(f'"{name}"', "oracle"), "oracle", policy, narrowed) is None
    refused = outside_the_rewrite(_derived(name, "oracle"), "oracle", policy, narrowed)
    assert isinstance(refused, Refusal) and refused.subject == name, refused


@pytest.mark.parametrize("name", ["Claim", '"claim"', "CLAIM"])
def test_on_duckdb_every_spelling_of_the_name_is_the_one_table(name):
    """DuckDB folds every name, quoted or not, so it holds one table of each name whatever its case."""
    assert outside_the_rewrite(_derived(name, "duckdb"), "duckdb", POLICY, NARROWED) is None


def test_a_keyed_write_s_copy_is_the_policy_s_read_only_over_its_own_table():
    assert outside_the_rewrite(_keyed('"Claim"'), "postgres", POLICY, NARROWED) is None
    refused = outside_the_rewrite(_keyed("Claim"), "postgres", POLICY, NARROWED)
    assert isinstance(refused, Refusal) and refused.subject == "Claim", refused


def test_two_narrowed_tables_one_name_apart_in_case_are_each_read_through_its_own_derived_table():
    """`"Claim"` and `claim`, both narrowed on PostgreSQL: each derived table is the rewrite of the table it reads."""
    narrowed = [Narrowing("Claim", rows=True, columns=False), Narrowing("claim", rows=True, columns=False)]
    policy = _policy({"Claim": {"id", "x"}, "claim": {"id", "x"}}, {"Claim": FILTER, "claim": FILTER})
    text = (f'SELECT a.id FROM (SELECT mnemiq_source.id, mnemiq_source.x FROM "Claim" AS mnemiq_source WHERE '
            f"{PLACEHOLDER} OFFSET 0) AS a JOIN (SELECT mnemiq_source_1.id, mnemiq_source_1.x FROM claim AS "
            f"mnemiq_source_1 WHERE mnemiq_row_filter_fedcba9876543210 OFFSET 0) AS b ON a.id = b.id")
    assert outside_the_rewrite(text, "postgres", policy, narrowed) is None
    # `"CLAIM"` is a third table, neither of the two.
    refused = outside_the_rewrite(text.replace('"Claim"', '"CLAIM"'), "postgres", policy, narrowed)
    assert isinstance(refused, Refusal), refused


# --- run on PostgreSQL, with a case variant of the table and without one ----------------------------------------------

ROWS = [(1, "Claim-hidden"), (2, "Claim-2"), (3, "Claim-3")]  # the filter admits 2 and 3
VARIANT_ROWS = [(i, f"claim-secret-{i}") for i in range(1, 5)]  # claim: not granted


@pytest.fixture(params=["with a case variant", "without one"])
def server(request):
    import psycopg

    con = psycopg.connect(server_dsn(), autocommit=True)
    variant = request.param == "with a case variant"

    def fill():
        for table in ('"Claim"', "claim", "sink"):
            con.execute(f"DROP TABLE IF EXISTS pg_temp.{table}")
        con.execute('CREATE TEMPORARY TABLE "Claim" (id INT PRIMARY KEY, x VARCHAR)')
        con.execute("CREATE TEMPORARY TABLE sink (id INT, x VARCHAR)")
        with con.cursor() as cursor:
            cursor.executemany('INSERT INTO "Claim" VALUES (%s, %s)', ROWS)
            if variant:
                con.execute("CREATE TEMPORARY TABLE claim (id INT PRIMARY KEY, x VARCHAR)")
                cursor.executemany("INSERT INTO claim VALUES (%s, %s)", VARIANT_ROWS)

    def rows(table):
        return con.execute(f"SELECT id, x FROM pg_temp.{table} ORDER BY id").fetchall()

    def run(text):
        cursor = con.execute(text)
        return cursor.fetchall() if cursor.description else None

    fill()
    yield run, rows, variant
    con.close()


def _unchanged_variant(rows, variant):
    if variant:
        assert rows("claim") == VARIANT_ROWS


def test_a_read_returns_the_quoted_table_s_admitted_rows(server):
    run, rows, variant = server
    verdict = _read('SELECT id, x FROM "Claim" ORDER BY id', "postgres")
    assert isinstance(verdict, Approved), verdict
    assert run(verdict.target_sql) == ROWS[1:], verdict.target_sql


def test_an_insert_copies_the_quoted_table_s_admitted_rows(server):
    run, rows, variant = server
    verdict = _write('INSERT INTO sink (id, x) SELECT id, x FROM "Claim"', "postgres")
    assert isinstance(verdict, ApprovedWrite), verdict
    run(verdict.target_sql)
    assert rows("sink") == ROWS[1:], verdict.target_sql
    _unchanged_variant(rows, variant)


def test_an_update_changes_the_quoted_table_s_admitted_row(server):
    run, rows, variant = server
    verdict = _write("""UPDATE "Claim" SET x = 'u' WHERE id = 2 RETURNING id, x""", "postgres")
    assert isinstance(verdict, ApprovedWrite), verdict
    assert run(verdict.target_sql) == [(2, "u")], verdict.target_sql
    assert rows('"Claim"') == [ROWS[0], (2, "u"), ROWS[2]]
    _unchanged_variant(rows, variant)


def test_an_update_whose_condition_fails_on_a_value_reads_the_quoted_table(server):
    """The keyed write asks its condition of the copy of the admitted rows: a value of another table, or of a row the
    filter hides, never reaches it."""
    run, rows, variant = server
    verdict = _write("""UPDATE "Claim" SET x = 'u' WHERE CAST(substring(x FROM 7) AS INTEGER) = 3""", "postgres")
    assert isinstance(verdict, ApprovedWrite), verdict
    run(verdict.target_sql)
    assert rows('"Claim"') == [ROWS[0], ROWS[1], (3, "u")]
    _unchanged_variant(rows, variant)


def test_a_delete_removes_the_quoted_table_s_admitted_row_alone(server):
    run, rows, variant = server
    for sql, returned in [('DELETE FROM "Claim" WHERE id = 1 RETURNING id', []),  # hidden by the filter
                          ('DELETE FROM "Claim" WHERE id = 3 RETURNING id', [(3,)])]:
        verdict = _write(sql, "postgres")
        assert isinstance(verdict, ApprovedWrite), verdict
        assert run(verdict.target_sql) == returned, verdict.target_sql
    assert rows('"Claim"') == ROWS[:2]
    _unchanged_variant(rows, variant)


# --- ONLY: an inheritance parent read alone stays read alone -----------------------------------------------------------

@pytest.mark.parametrize("sql", ['SELECT id FROM ONLY "Claim"', 'INSERT INTO sink (id, x) SELECT id, x FROM ONLY "Claim"',
                                 """UPDATE ONLY "Claim" SET x = 'u' WHERE id = 2"""])
def test_a_read_written_with_only_keeps_only_in_the_rewrite(sql):
    verdict = (_read if sql.startswith("SELECT") else _write)(sql, "postgres")
    assert isinstance(verdict, (Approved, ApprovedWrite)), verdict
    read = _read_tables(verdict.target_sql, "postgres")
    assert [bool(table.args.get("only")) for table in read] == [True], verdict.target_sql


def test_a_read_written_without_only_is_sent_without_it():
    verdict = _read('SELECT id FROM "Claim"', "postgres")
    assert [bool(t.args.get("only")) for t in _read_tables(verdict.target_sql, "postgres")] == [False]


@pytest.fixture
def inheritance():
    """"Claim" with rows 1 and 2, and a child table inheriting it with row 3; sink empty."""
    import psycopg

    con = psycopg.connect(server_dsn(), autocommit=True)
    for table in ("claim_child", '"Claim"', "sink"):
        con.execute(f"DROP TABLE IF EXISTS pg_temp.{table}")
    con.execute('CREATE TEMPORARY TABLE "Claim" (id INT, x VARCHAR)')
    con.execute('CREATE TEMPORARY TABLE claim_child () INHERITS ("Claim")')
    con.execute("CREATE TEMPORARY TABLE sink (id INT, x VARCHAR)")
    con.execute("""INSERT INTO "Claim" VALUES (1, 'parent-1'), (2, 'parent-2')""")
    con.execute("INSERT INTO claim_child VALUES (3, 'child-3')")

    def run(text):
        cursor = con.execute(text)
        return cursor.fetchall() if cursor.description else None

    yield run
    con.close()


def test_a_filtered_read_of_only_the_parent_returns_no_child_row(inheritance):
    run = inheritance
    verdict = _read('SELECT id, x FROM ONLY "Claim" ORDER BY id', "postgres", filters={"Claim": "id > 0"})
    assert run(verdict.target_sql) == [(1, "parent-1"), (2, "parent-2")], verdict.target_sql
    every = _read('SELECT id, x FROM "Claim" ORDER BY id', "postgres", filters={"Claim": "id > 0"})
    assert run(every.target_sql) == [(1, "parent-1"), (2, "parent-2"), (3, "child-3")]  # the control


def test_an_insert_from_only_the_parent_copies_no_child_row(inheritance):
    run = inheritance
    verdict = _write('INSERT INTO sink (id, x) SELECT id, x FROM ONLY "Claim"', "postgres", filters={"Claim": "id > 0"})
    run(verdict.target_sql)
    assert run("SELECT id, x FROM pg_temp.sink ORDER BY id") == [(1, "parent-1"), (2, "parent-2")]


def test_an_update_of_only_the_parent_changes_no_child_row(inheritance):
    run = inheritance
    verdict = _write("""UPDATE ONLY "Claim" SET x = 'u' WHERE id > 0""", "postgres", filters={"Claim": "id > 0"})
    assert isinstance(verdict, ApprovedWrite), verdict
    run(verdict.target_sql)
    assert run('SELECT id, x FROM pg_temp."Claim" ORDER BY id') == [(1, "u"), (2, "u"), (3, "child-3")]


# --- each read the rewrite puts in, found once, over its own table -----------------------------------------------------

def _pinned(pin, obj, written):
    from mnemiq.sql.rls import PinnedRead

    return PinnedRead(pin=pin, object=obj, source=sqlglot.parse_one(f"SELECT 1 FROM {written}", read="postgres")
                      .find(exp.Table))


def _fenced(name, pin="mnemiq_source", alias="a"):
    return (f"(SELECT {pin}.id, {pin}.x FROM {name} AS {pin} WHERE {PLACEHOLDER} OFFSET 0) AS {alias}")


TWINS = _policy({"Claim": {"id", "x"}, "claim": {"id", "x"}}, {"Claim": FILTER, "claim": FILTER})
TWINS_NARROWED = [Narrowing("Claim", rows=True, columns=False), Narrowing("claim", rows=True, columns=False)]


def _twins_reads():
    return [_pinned("mnemiq_source", "Claim", '"Claim"'), _pinned("mnemiq_source_1", "claim", "claim")]


def _twins(first, second):
    return (f"SELECT a.id FROM {_fenced(first)} JOIN {_fenced(second, 'mnemiq_source_1', 'b')} ON a.id = b.id")


def test_each_pinned_read_is_over_the_table_it_was_made_over():
    assert outside_the_rewrite(_twins('"Claim"', "claim"), "postgres", TWINS, TWINS_NARROWED,
                               reads=_twins_reads()) is None


@pytest.mark.parametrize("text", [
    _twins("claim", "claim"),  # both over claim: none over "Claim"
    _twins("claim", '"Claim"'),  # the two swapped
    f"SELECT a.id FROM {_fenced('other')} JOIN {_fenced('claim', 'mnemiq_source_1', 'b')} ON 1 = 1",  # another table
    f"SELECT b.id FROM {_fenced('claim', 'mnemiq_source_1', 'b')}",  # one read missing
    f"SELECT a.id FROM {_fenced(chr(34) + 'Claim' + chr(34))} JOIN {_fenced('claim', 'mnemiq_source_1', 'b')} ON 1 = 1 "
    f"JOIN {_fenced('claim', 'mnemiq_source_1', 'c')} ON 1 = 1",  # one read twice
    _twins('"Claim"', "claim").replace("mnemiq_source_1", "mnemiq_source_7"),  # a pin the rewrite did not make
    _twins('"Claim"', "claim") + " JOIN claim ON 1 = 1",  # a read of a narrowed table without a pin
    _twins('"Claim"', "claim").replace('FROM "Claim"', 'FROM ONLY "Claim"'),  # ONLY the statement did not write
])
def test_a_pinned_read_over_another_table_or_missing_or_repeated_is_refused(text):
    refused = outside_the_rewrite(text, "postgres", TWINS, TWINS_NARROWED, reads=_twins_reads())
    assert isinstance(refused, Refusal), refused


def test_a_pinned_read_written_with_only_must_keep_it():
    reads = [_pinned("mnemiq_source", "Claim", 'ONLY "Claim"')]
    narrowed = [Narrowing("Claim", rows=True, columns=False)]
    with_only = f'SELECT a.id FROM {_fenced("ONLY " + chr(34) + "Claim" + chr(34))}'
    assert outside_the_rewrite(with_only, "postgres", POLICY, narrowed, reads=reads) is None
    refused = outside_the_rewrite(with_only.replace("ONLY ", ""), "postgres", POLICY, narrowed, reads=reads)
    assert isinstance(refused, Refusal), refused


def test_a_keyed_write_s_copy_is_held_to_its_pin():
    reads = [_pinned("mnemiq_source", "Claim", '"Claim"')]
    assert outside_the_rewrite(_keyed('"Claim"'), "postgres", POLICY, NARROWED, reads=reads) is None
    for other in ("Claim", "other"):
        refused = outside_the_rewrite(_keyed(other), "postgres", POLICY, NARROWED, reads=reads)
        assert isinstance(refused, Refusal), (other, refused)


@pytest.mark.parametrize("sql", ['SELECT x FROM "Claim"', 'INSERT INTO sink (id, x) SELECT id, x FROM "Claim"',
                                 """UPDATE "Claim" SET x = 'u' WHERE id = 2"""])
def test_the_deciders_hold_the_text_that_runs_to_the_reads_the_rewrite_made(monkeypatch, sql):
    """A rewrite reading another table by its pin is refused, on the read path and the write path alike."""
    import mnemiq.sql.rls as rls

    monkeypatch.setattr(rls, "_spelled_table", lambda table, engine: exp.to_table("sink"))
    refused = (_read if sql.startswith("SELECT") else _write)(sql, "postgres")
    assert isinstance(refused, Refusal) and "access policy's rewrite" in refused.message, refused


# --- Oracle: a filtered derived table holds its fence -------------------------------------------------------------------

ORACLE_FILTERED = AccessPolicy(row_filters={"CLAIM": "ID > 0"}, policy_schema={"CLAIM": {"ID", "X"}})
ORACLE_FENCED = f"SELECT c.ID FROM (SELECT MNEMIQ_SOURCE.ID FROM CLAIM MNEMIQ_SOURCE WHERE {PLACEHOLDER} AND ROWNUM > 0) c"


@pytest.mark.parametrize("text,accepted", [
    (ORACLE_FENCED, True),
    (ORACLE_FENCED.replace(" AND ROWNUM > 0", ""), False),  # the fence alone removed
    (ORACLE_FENCED.replace("ROWNUM", '"ROWNUM"'), False),  # a column named ROWNUM is no fence
    (ORACLE_FENCED.replace("ROWNUM > 0", "ROWNUM > '0'"), False),
    (ORACLE_FENCED.replace("ROWNUM > 0", "ROWNUM > 0 AND ROWNUM > 0"), False),
])
def test_an_oracle_filtered_derived_table_must_hold_its_fence(text, accepted):
    refused = outside_the_rewrite(text, "oracle", ORACLE_FILTERED, [Narrowing("CLAIM", rows=True, columns=False)])
    assert (refused is None) is accepted, refused


def test_an_oracle_filtered_read_is_sent_fenced_and_approved():
    verdict = decide("SELECT ID FROM CLAIM", {"CLAIM": {"ID", "X"}}, dialect="oracle", target="oracle",
                     policy=ORACLE_FILTERED)
    assert isinstance(verdict, Approved) and "ROWNUM > 0" in verdict.target_sql, verdict


# --- a federation: the catalog as written ------------------------------------------------------------------------------

FEDERATED = {"Finance.Claim": {"id", "x"}, "Finance.Ent": {"id"}}


@pytest.mark.parametrize("filters", [None, {"Finance.Claim": "id > 0"},
                                     {"Finance.Claim": 'id IN (SELECT e.id FROM "Finance".Ent e)'}])
def test_a_federated_catalog_written_quoted_is_sent_quoted(filters):
    policy = AccessPolicy(row_filters=filters or {}, policy_schema=FEDERATED)
    verdict = decide('SELECT x FROM "Finance"."Claim"', {"Finance.Claim": {"id", "x"}}, dialect="duckdb",
                     target="duckdb", policy=policy, registry={"Finance": "main"})
    assert isinstance(verdict, Approved), verdict
    assert '"Finance".main."Claim"' in verdict.target_sql, verdict.target_sql
    if filters and "Ent" in filters["Finance.Claim"]:
        assert '"Finance".main.Ent' in verdict.target_sql, verdict.target_sql
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS \"Finance\"")
    con.execute('CREATE TABLE "Finance".main."Claim" (id INT, x VARCHAR)')
    con.execute('CREATE TABLE "Finance".main.Ent (id INT)')
    con.execute("""INSERT INTO "Finance".main."Claim" VALUES (1, 'a'), (2, 'b')""")
    con.execute('INSERT INTO "Finance".main.Ent VALUES (2)')
    expected = [("b",)] if filters and "Ent" in filters["Finance.Claim"] else [("a",), ("b",)]
    assert sorted(con.execute(verdict.target_sql).fetchall()) == expected, verdict.target_sql


@pytest.mark.parametrize("pinned", [False, True])
def test_a_federated_derived_table_is_the_rewrite_of_its_table_as_sent(pinned):
    """A federation sends `catalog.table` as `catalog.schema.table`: that is the narrowed table, read through its
    derived table, with the rewrite's reads given and without them."""
    policy = AccessPolicy(row_filters={"pg.claim": "id > 0"}, policy_schema={"pg.claim": {"id", "x"}})
    reads = [_pinned("mnemiq_source", "pg.claim", "pg.claim")] if pinned else None
    text = f"SELECT a.id FROM {_fenced('pg.public.claim')}"
    assert outside_the_rewrite(text, "duckdb", policy, [Narrowing("pg.claim", rows=True, columns=False)],
                               {"pg": "public"}, reads=reads) is None


# --- DuckDB: a table named with a dot, beside a schema-qualified table of the same parts ------------------------------

class _DuckSource:
    """A DuckDB source the deciders ask to prove each statement (`prove`), here in memory."""

    dialect = "duckdb"

    def __init__(self, con):
        self.con = con

    def execute(self, sql, timeout_s=None):
        return self.con.execute(sql).fetchall()


def _dotted(with_the_schema_table):
    con = duckdb.connect()
    con.execute('CREATE TABLE "sales.2026" (id INT, x VARCHAR)')
    con.execute("""INSERT INTO "sales.2026" VALUES (1, 'the table named sales.2026')""")
    con.execute("CREATE TABLE sink (id INT, x VARCHAR)")
    if with_the_schema_table:
        con.execute('CREATE SCHEMA sales')
        con.execute('CREATE TABLE sales."2026" (id INT, x VARCHAR)')
        con.execute("""INSERT INTO sales."2026" VALUES (1, 'table 2026 of schema sales')""")
    return con


DOTTED = {"sales.2026": {"id", "x"}, "sink": {"id", "x"}}
DOTTED_POLICY = AccessPolicy(row_filters={"sales.2026": "id > 0"}, policy_schema=DOTTED)


@pytest.mark.parametrize("with_the_schema_table", [True, False])
def test_on_duckdb_a_table_named_with_a_dot_is_read_and_not_the_schema_qualified_one(with_the_schema_table):
    """Proved by the source: the rewrite reads the table named "sales.2026" whether or not schema sales has a table
    2026 (where it has none the rewrite was refused while it read sales."2026")."""
    con = _dotted(with_the_schema_table)
    verdict = decide('SELECT x FROM "sales.2026"', {t: set(c) for t, c in DOTTED.items()}, adapter=_DuckSource(con),
                     dialect="duckdb", target="duckdb", policy=DOTTED_POLICY)
    assert isinstance(verdict, Approved), verdict
    assert con.execute(verdict.target_sql).fetchall() == [("the table named sales.2026",)], verdict.target_sql
    write = decide_write('INSERT INTO sink (id, x) SELECT id, x FROM "sales.2026"', {t: set(c) for t, c in DOTTED.items()},
                         GrantSet(frozenset(DOTTED), writable=frozenset(DOTTED)), adapter=_DuckSource(con),
                         policy=DOTTED_POLICY, dialect="duckdb", target="duckdb", writes_enabled=True)
    assert isinstance(write, ApprovedWrite), write
    con.execute(write.target_sql)
    assert con.execute("SELECT x FROM sink").fetchall() == [("the table named sales.2026",)], write.target_sql


# --- each column by the name the table stores it under ----------------------------------------------------------------

UPPER, LOWER = "Secret", "secret"
# (the table's columns, the grant's) for a column stored "Secret", alone and beside its case twin, each granted or not.
COLUMN_CASES = {
    "Secret alone": ({"id", UPPER}, {"id", UPPER}),
    "twin, Secret granted": ({"id", UPPER, LOWER}, {"id", UPPER}),
    "twin, secret granted": ({"id", UPPER, LOWER}, {"id", LOWER}),
    "twin, both granted": ({"id", UPPER, LOWER}, {"id", UPPER, LOWER}),
}


def _spelled(column):
    return f'"{column}"' if column != column.lower() else column


def _column_statements(granted):
    """A read, a read with a condition, an INSERT ... SELECT, an UPDATE and a DELETE of claim's granted columns."""
    named = [c for c in (UPPER, LOWER) if c in granted]
    first = _spelled(named[0])
    return {
        "read": f"SELECT id, {', '.join(_spelled(c) for c in named)} FROM claim ORDER BY id",
        "read by a condition": f"SELECT id FROM claim WHERE {first} = '{named[0]}-2' ORDER BY id",
        "insert": f"INSERT INTO sink (id, x) SELECT id, {first} FROM claim",
        "update": f"UPDATE claim SET {first} = 'u' WHERE id = 1 RETURNING id, {first}",
        "delete": f"DELETE FROM claim WHERE {first} = '{named[0]}-2' RETURNING id",
    }


def _column_verdict(sql, case, filters=None, masked=frozenset()):
    schema, granted = COLUMN_CASES[case]
    visible = {"claim": set(granted), "sink": {"id", "x"}}
    policy = AccessPolicy(row_filters=filters or {}, masked=set(masked),
                          policy_schema={"claim": set(schema), "sink": {"id", "x"}})
    if sql.startswith("SELECT"):
        return decide(sql, {t: set(c) for t, c in visible.items()}, dialect="postgres", target="postgres", policy=policy)
    return decide_write(sql, {t: set(c) for t, c in visible.items()}, GrantSet(frozenset(visible), writable=frozenset(
        visible)), policy=policy, dialect="postgres", target="postgres", writes_enabled=True)


def _projected(text, engine):
    """Each identifier a derived table or WITH query of `text` projects from its table, by its pin."""
    tree = sqlglot.parse_one(text, read=engine)
    return [p.this for select in tree.find_all(exp.Select) if select.find_ancestor(exp.Subquery, exp.CTE) is not None
            for p in select.expressions
            if isinstance(p, exp.Column) and p.table.lower().startswith("mnemiq_source")]


COLUMN_CELLS = [(case, label) for case, (_, granted) in COLUMN_CASES.items() for label in _column_statements(granted)]


@pytest.mark.parametrize("case,label", COLUMN_CELLS)
def test_the_rewrite_reads_each_granted_column_by_its_stored_name_and_no_other(case, label):
    """On PostgreSQL each column the policy's derived table or filtered copy projects is read as a granted column: a
    column stored as "Secret" is projected `"Secret"`, never the bare word, which is its case twin secret."""
    from mnemiq.sql.identifiers import resolve

    _, granted = COLUMN_CASES[case]
    verdict = _column_verdict(_column_statements(granted)[label], case, {"claim": "id > 0"})
    assert isinstance(verdict, (Approved, ApprovedWrite)), verdict
    read = [resolve(i.name, quoted=bool(i.args.get("quoted")), dialect="postgres")
            for i in _projected(verdict.target_sql, "postgres") if i.name not in ("tableoid", "ctid")]
    assert read and set(read) <= set(granted), verdict.target_sql
    assert all(i.args.get("quoted") for i in _projected(verdict.target_sql, "postgres") if i.name == UPPER)


@pytest.mark.parametrize("engine,spelled", [("postgres", '"Secret"'), ("duckdb", "Secret"), ("oracle", '"Secret"')])
def test_a_column_stored_with_upper_case_letters_is_projected_as_each_engine_reads_it(engine, spelled):
    """Quoted on PostgreSQL; bare on DuckDB, which reads every spelling of a name alike; quoted on Oracle, as before."""
    table, key = ("CLAIM", "ID") if engine == "oracle" else ("claim", "id")  # as each engine stores the bare word
    schema = {table: {key, UPPER}}
    verdict = decide(f'SELECT {key}, "Secret" FROM {table}', schema, dialect=engine, target=engine,
                     policy=AccessPolicy(row_filters={table: f"{key} > 0"}, policy_schema=schema))
    assert isinstance(verdict, Approved), verdict
    secret = [i for i in _projected(verdict.target_sql, engine) if i.name == UPPER]
    assert [i.sql(dialect=engine) for i in secret] == [spelled], verdict.target_sql


@pytest.mark.parametrize("engine", ["postgres", "duckdb"])
@pytest.mark.parametrize("name", ["*", "a b", 'A"B', "{{"])
def test_a_column_whose_name_is_no_bare_word_is_projected_quoted_never_as_a_star(engine, name):
    """A column named `*` is that column, never every column of the table; `a b` and `A"B` are one name each."""
    from mnemiq.sql.rls import _derived_table

    printed = _derived_table(exp.to_table("claim"), "claim", {"id", name}, set(), sqlglot.parse_one("id > 0"),
                             engine=engine, pin=exp.to_identifier("mnemiq_source")).sql(dialect=engine)
    try:
        inner = sqlglot.parse_one(f"SELECT 1 FROM {printed}", read=engine).find(exp.Subquery).this
    except sqlglot.errors.ParseError:
        inner = None
    assert inner is not None, printed  # the derived table reads back
    assert not any(isinstance(p.this, exp.Star) for p in inner.expressions if isinstance(p, exp.Column)), printed
    assert {p.alias_or_name for p in inner.expressions} == {"id", name}, printed


@pytest.mark.parametrize("case", ["Secret alone", "twin, Secret granted"])
def test_a_masked_column_stored_with_upper_case_letters_keeps_its_stored_name(case):
    verdict = _column_verdict('SELECT id, "Secret" FROM claim', case, {"claim": "id > 0"}, {("claim", UPPER)})
    assert isinstance(verdict, Approved), verdict
    assert 'NULL AS "Secret"' in verdict.target_sql, verdict.target_sql


def _column_derived(projection, engine="postgres"):
    if engine == "oracle":
        return (f'SELECT c.ID FROM (SELECT MNEMIQ_SOURCE.ID, {projection} FROM "claim" MNEMIQ_SOURCE WHERE '
                f"{PLACEHOLDER} AND ROWNUM > 0) c")
    return (f"SELECT c.id FROM (SELECT mnemiq_source.id, {projection} FROM claim AS mnemiq_source WHERE {PLACEHOLDER} "
            "OFFSET 0) AS c")


@pytest.mark.parametrize("engine,granted,projection,accepted", [
    ("postgres", {"id", UPPER}, 'mnemiq_source."Secret"', True),
    ("postgres", {"id", UPPER}, "mnemiq_source.Secret", False),  # the twin secret
    ("postgres", {"id", UPPER}, "mnemiq_source.secret", False),
    ("postgres", {"id", LOWER}, 'mnemiq_source."Secret"', False),
    ("postgres", {"id", UPPER, LOWER}, "mnemiq_source.Secret", True),  # reads secret, which is granted
    ("duckdb", {"id", UPPER}, "mnemiq_source.Secret", True),  # DuckDB reads every spelling alike
    ("duckdb", {"id", UPPER}, "mnemiq_source.other", False),
    ("oracle", {"ID", UPPER}, 'MNEMIQ_SOURCE."Secret"', True),
    ("oracle", {"ID", UPPER}, "MNEMIQ_SOURCE.Secret", False),  # SECRET
])
def test_the_check_of_the_text_that_runs_reads_each_projected_column_against_the_grant(engine, granted, projection,
                                                                                       accepted):
    visible = {"claim": granted}
    policy = AccessPolicy(row_filters={"claim": "1 = 1"}, policy_schema={"claim": {"id", "ID", UPPER, LOWER}})
    refused = outside_the_rewrite(_column_derived(projection, engine), engine, policy,
                                  [Narrowing("claim", rows=True, columns=False)], visible=visible)
    assert (refused is None) is accepted, refused


def test_a_keyed_write_s_copy_projecting_a_column_by_another_name_is_refused():
    copy = ("WITH mnemiq_fence AS MATERIALIZED (SELECT mnemiq_source.tableoid AS mnemiq_row_oid, mnemiq_source.ctid AS "
            "mnemiq_row_key, mnemiq_source.id, {} FROM claim AS mnemiq_source WHERE "
            f"{PLACEHOLDER}), mnemiq_keys AS MATERIALIZED (SELECT claim.mnemiq_row_oid, claim.mnemiq_row_key FROM "
            "mnemiq_fence AS claim WHERE id = 1) UPDATE claim SET x = 'u' WHERE (SELECT COUNT(*) FROM mnemiq_keys) >= 0 "
            "AND (claim.tableoid, claim.ctid) IN (SELECT mnemiq_keys.mnemiq_row_oid, mnemiq_keys.mnemiq_row_key FROM "
            "mnemiq_keys)")
    policy = AccessPolicy(row_filters={"claim": "1 = 1"}, policy_schema={"claim": {"id", UPPER, LOWER}})
    narrowed, visible = [Narrowing("claim", rows=True, columns=False)], {"claim": {"id", UPPER}}
    assert outside_the_rewrite(copy.format('mnemiq_source."Secret"'), "postgres", policy, narrowed,
                               visible=visible) is None
    refused = outside_the_rewrite(copy.format("mnemiq_source.Secret"), "postgres", policy, narrowed, visible=visible)
    assert isinstance(refused, Refusal), refused


@pytest.mark.parametrize("label", ["read", "read by a condition", "insert", "update"])
def test_a_rewrite_projecting_a_column_by_another_name_is_refused_by_the_check_of_the_text_that_runs(monkeypatch,
                                                                                                    label):
    """The deciders hand the check the grant: a rewrite naming "Secret" by the bare word, which PostgreSQL reads as
    the ungranted twin secret, is refused, on the read path and the write path alike. (A DELETE whose condition names
    "Secret" is refused before, its condition naming no column of such a copy.)"""
    import mnemiq.sql.rls as rls

    monkeypatch.setattr(rls, "_stored_column", lambda name, engine: exp.to_identifier(name, quoted=False))
    sql = _column_statements(COLUMN_CASES["twin, Secret granted"][1])[label]
    refused = _column_verdict(sql, "twin, Secret granted", {"claim": "id > 0"})
    assert isinstance(refused, Refusal) and "access policy's rewrite" in refused.message, refused


@pytest.fixture
def columns_server():
    import psycopg

    con = psycopg.connect(server_dsn(), autocommit=True)

    def fill(case):
        schema, _ = COLUMN_CASES[case]
        named = [c for c in (UPPER, LOWER) if c in schema]
        con.execute("DROP TABLE IF EXISTS pg_temp.claim")
        con.execute("DROP TABLE IF EXISTS pg_temp.sink")
        con.execute(f"CREATE TEMPORARY TABLE claim (id INT PRIMARY KEY, "
                    f"{', '.join(_spelled(c) + ' VARCHAR' for c in named)})")
        con.execute("CREATE TEMPORARY TABLE sink (id INT, x VARCHAR)")
        for i in (1, 2, 3):
            con.execute(f"INSERT INTO claim VALUES ({i}, {', '.join(repr(f'{c}-{i}') for c in named)})")
        return named

    def run(case, text):
        """The rows `text` returns (None for none) and the tables after it, over the case's tables made anew."""
        named = fill(case)
        cursor = con.execute(text)
        got = cursor.fetchall() if cursor.description else None
        listed = ", ".join(_spelled(c) for c in named)
        return got, (con.execute(f"SELECT id, {listed} FROM pg_temp.claim ORDER BY id").fetchall(),
                     con.execute("SELECT id, x FROM pg_temp.sink ORDER BY id").fetchall())

    yield run
    con.close()


@pytest.mark.parametrize("case,label", COLUMN_CELLS)
def test_a_filtered_statement_answers_as_the_unpoliced_one_and_reads_no_ungranted_twin(columns_server, case, label):
    """Under a row filter that admits every row each statement returns and leaves what it does with no policy, and no
    value of a column the grant leaves out appears in what it returns or copies."""
    schema, granted = COLUMN_CASES[case]
    sql = _column_statements(granted)[label]
    unpoliced, governed = _column_verdict(sql, case), _column_verdict(sql, case, {"claim": "id > 0"})
    assert isinstance(unpoliced, (Approved, ApprovedWrite)) and isinstance(governed, (Approved, ApprovedWrite)), (
        unpoliced, governed)
    expected, answered = columns_server(case, unpoliced.target_sql), columns_server(case, governed.target_sql)
    assert answered == expected, governed.target_sql
    left_out = [c for c in schema - granted if c != "id"]
    assert not any(f"{c}-" in repr((answered[0], answered[1][1])) for c in left_out), answered


@pytest.mark.parametrize("case", ["Secret alone", "twin, Secret granted", "twin, both granted"])
def test_a_masked_column_reads_null_under_its_stored_name(columns_server, case):
    _, granted = COLUMN_CASES[case]
    named = [c for c in (UPPER, LOWER) if c in granted]
    verdict = _column_verdict(f"SELECT id, {', '.join(_spelled(c) for c in named)} FROM claim ORDER BY id", case,
                              {"claim": "id > 0"}, {("claim", UPPER)})
    assert isinstance(verdict, Approved), verdict
    rows, _ = columns_server(case, verdict.target_sql)
    # A mask holds every spelling of its column's name, so both twins read NULL where both are read.
    assert rows == [(i, *[None] * len(named)) for i in (1, 2, 3)], verdict.target_sql


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1 and f"tests/{Path(__file__).name}" in step[0], step

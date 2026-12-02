import sqlite3

import pyarrow as pa
import pytest

from mnemiq.adapters.sqlite import SQLiteAdapter


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE "order" (id INTEGER, customer_id INTEGER, amount REAL);
        INSERT INTO customer VALUES (1,'Ada','NYC'),(2,'Bo',NULL);
        INSERT INTO "order" VALUES (10,1,4.5),(11,1,NULL),(12,2,7.0);
        """
    )
    con.commit()
    con.close()
    return str(path)


def test_introspect_lists_user_tables(db):
    assert sorted(SQLiteAdapter(db).introspect()) == ["customer", "order"]


def test_list_columns_gives_table_column_type(db):
    cols = SQLiteAdapter(db).list_columns()
    assert ("customer", "name", "TEXT") in cols
    assert ("order", "amount", "REAL") in cols


def test_execute_returns_tuples(db):
    rows = SQLiteAdapter(db).execute("SELECT count(*) FROM customer")
    assert rows == [(2,)]


def test_execute_arrow_returns_a_typed_table(db):
    table = SQLiteAdapter(db).execute_arrow('SELECT amount FROM "order" ORDER BY amount')
    assert isinstance(table, pa.Table)
    assert table.schema.names == ["amount"]
    assert table.num_rows == 3  # NULLs included


def test_execute_arrow_on_empty_result_keeps_the_columns(db):
    table = SQLiteAdapter(db).execute_arrow("SELECT id, name FROM customer WHERE id = -1")
    assert table.schema.names == ["id", "name"]
    assert table.num_rows == 0


def test_duplicate_output_column_names_are_preserved(db):
    # BIRD candidates can alias two columns the same; a dict-keyed table would collapse them
    table = SQLiteAdapter(db).execute_arrow('SELECT id AS n, customer_id AS n FROM "order"')
    assert table.schema.names == ["n", "n"]
    assert table.num_columns == 2


def test_the_database_is_read_only(db):
    with pytest.raises(Exception):
        SQLiteAdapter(db).execute("CREATE TABLE evil (x INT)")


def test_foreign_keys_reads_declared_constraints(tmp_path):
    path = tmp_path / "fk.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE parent (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE child (
            id INTEGER PRIMARY KEY,
            pid INTEGER REFERENCES parent(id),
            note TEXT
        );
        """
    )
    con.commit()
    con.close()

    fks = SQLiteAdapter(str(path)).foreign_keys()
    # (from_table, from_col, to_table, to_col, constraint_id)
    assert any(fk[:4] == ("child", "pid", "parent", "id") for fk in fks)


def test_foreign_keys_empty_when_none_declared(db):
    # the `db` fixture (customer/order) declares no FKs
    assert SQLiteAdapter(db).foreign_keys() == []


def test_a_runaway_query_is_interrupted(db):
    # a recursive CTE that never stops; the interrupt must end it
    runaway = "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT count(*) FROM r"
    with pytest.raises(Exception) as exc:
        SQLiteAdapter(db).execute_arrow(runaway, timeout_s=0.5)
    assert "interrupt" in str(exc.value).lower() or "timed out" in str(exc.value).lower()


def test_a_mixed_type_sqlite_column_is_read_as_text(tmp_path):
    # SQLite lets one column hold values of several types; pyarrow refuses to build such a column (M299).
    path = tmp_path / "mixed.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (v)")
    con.executemany("INSERT INTO t VALUES (?)", [(1,), ("a",), (None,)])
    con.commit()
    con.close()
    table = SQLiteAdapter(str(path)).execute_arrow("SELECT v FROM t ORDER BY rowid")
    assert table.column("v").to_pylist() == ["1", "a", None]



def test_a_datetime_column_read_natively_does_not_yet_match_its_duckdb_reading(tmp_path):
    # The known residual of grading a control natively (owner, 2026-12-02): DuckDB types a DATETIME-declared column a
    # timestamp, which the grader spells with a 'T'; SQLite returns its stored text, with a space. Making the two
    # compare alike changes the grading contract the second grader shares, so it starts there, not here.
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import SourceSpec
    from mnemiq.eval.grade import results_match

    path = tmp_path / "when.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, happened DATETIME)")
    con.execute("INSERT INTO events VALUES (1, '2020-01-02 03:04:05')")
    con.commit()
    con.close()
    duck = adapter_for(SourceSpec(id="when", kind="sqlite", target=str(path), catalog="src", schema="main"))
    gold = duck.execute_arrow("SELECT happened FROM events")
    candidate = SQLiteAdapter(str(path)).execute_arrow("SELECT happened FROM events")
    assert type(gold.column(0).to_pylist()[0]).__name__ == "datetime"   # the premise: DuckDB reads a timestamp
    assert not results_match(gold, candidate)

def test_a_path_with_a_hash_or_question_mark_is_opened_read_only_as_itself(tmp_path):
    # Spliced raw into a `file:` URI, a '#' or '?' ends the path early: SQLite would open (and create) another file,
    # read-write, and every statement would fail as the caller's own error (M299's final review).
    folder = tmp_path / "run#1?x"
    folder.mkdir()
    path = folder / "db.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (v)")
    con.execute("INSERT INTO t VALUES (7)")
    con.commit()
    con.close()
    adapter = SQLiteAdapter(str(path))
    assert adapter.execute_arrow("SELECT v FROM t").column("v").to_pylist() == [7]
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        adapter.execute("CREATE TABLE u (v)")
    adapter.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run#1?x"]   # nothing created beside it

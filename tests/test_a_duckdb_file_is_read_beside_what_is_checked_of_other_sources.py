"""A DuckDB file and a PostgreSQL or SQLite source go through the same adapter, and what is done for the one is not done for
the other: a file's plain tables are told from what else it keeps (`mnemiq.adapters.duckdb_file`), where the others' statements
are checked under a call's locks (`mnemiq.adapters.call_locks`); and each refuses a statement in its own words."""

from __future__ import annotations

import ast
import collections
import contextlib
import sqlite3
from pathlib import Path

import duckdb
import pytest

from mnemiq.adapters import call_locks
from mnemiq.adapters import duckdb as duckdb_module
from mnemiq.adapters.base import OutsideTheSource, StatementRefused
from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.duckdb_file import NOT_A_PLAIN_TABLE, OUTSIDE_THE_FILE

ROWS = "CREATE TABLE t (id INTEGER, n INTEGER); INSERT INTO t VALUES (1, 2); CREATE VIEW v AS SELECT id FROM t;"
SWITCHES = ("enable_external_access", "python_enable_replacements", "autoload_known_extensions", "autoinstall_known_extensions")


def _adapter(kind: str, folder: Path, **how) -> DuckDBAdapter:
    """One over a file of `kind` that keeps a table and a view of it."""
    path = folder / f"source.{kind}"
    if not path.exists():
        with contextlib.closing((sqlite3 if kind == "sqlite" else duckdb).connect(str(path))) as con:
            con.executescript(ROWS) if kind == "sqlite" else con.execute(ROWS)
    return DuckDBAdapter(attach_target=str(path), attach_type=kind.upper(), extension="sqlite" if kind == "sqlite" else "",
                         catalog="src", table_schema="main", fk_via_postgres=False, **how)


def test_each_name_of_the_adapters_module_is_given_once():
    """One given twice is the later one everywhere, whatever the function between them was written for."""
    given = collections.Counter()
    for node in ast.parse(Path(duckdb_module.__file__).read_text()).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else ()
        given.update([node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                     [name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)])
        given.update(alias.asname or alias.name for alias in getattr(node, "names", ()) if isinstance(node, ast.ImportFrom))
    assert len(given) > 100 and [name for name, times in given.items() if times > 1] == []


@pytest.mark.parametrize("local_only", [False, True], ids=["connected", "local-only"])
@pytest.mark.parametrize(("kind", "trusted", "off"), [
    ("sqlite", False, True), ("sqlite", True, True), ("duckdb", False, True), ("duckdb", True, False)])
def test_external_access_is_off_but_for_a_duckdb_file_its_operator_trusts(tmp_path, kind, trusted, off, local_only):
    """Trust is of a DuckDB file's views alone. A local-only deployment's extensions are off whatever the source."""
    _adapter(kind, tmp_path)  # installs the scanner where it is not yet, as a connected run does
    adapter = _adapter(kind, tmp_path, trust_views=trusted, local_only=local_only)
    (set_to,) = adapter._con.cursor().execute("SELECT " + ", ".join(f"current_setting('{name}')" for name in SWITCHES)).fetchall()
    assert set_to == ((False,) * 4 if off else (True, True, not local_only, not local_only))
    assert adapter.execute("SELECT n FROM t") == [(2,)] and (adapter._plain is not None) is (kind == "duckdb" and not trusted)


@pytest.mark.parametrize("trusted", [False, True], ids=["not trusted", "trusted"])
def test_a_duckdb_files_statement_takes_no_locks_and_is_no_transaction_of_a_call(tmp_path, monkeypatch, trusted):
    """Neither read nor written; where a SQLite file's is, beside it."""
    made, init, begun, statement_cursor = [], call_locks._Locks.__init__, [], duckdb_module.statement_cursor
    monkeypatch.setattr(call_locks._Locks, "__init__", lambda self, *args: made.append(self) or init(self, *args))
    monkeypatch.setattr(duckdb_module, "statement_cursor", lambda *args, transaction=False: (
        begun.append(transaction) or statement_cursor(*args, transaction=transaction)))
    adapter = _adapter("duckdb", tmp_path, trust_views=trusted, read_only=False)
    assert adapter.execute("UPDATE t SET n = 3") == [(1,)] and adapter.execute("SELECT n FROM t") == [(3,)]
    assert adapter.execute("EXPLAIN SELECT n FROM t") and adapter.execute("DELETE FROM t WHERE id = 5") == [(0,)]
    if trusted:
        assert adapter.execute("SELECT id FROM v") == [(1,)]
        assert adapter.execute("BEGIN; UPDATE t SET n = 4; ROLLBACK; SELECT n FROM t") == [(3,)]
    assert made == [] and begun and not any(begun)
    assert _adapter("sqlite", tmp_path).execute("SELECT id FROM v") == [(1,)] and len(made) == 1 and any(begun)


NEEDS_AN_EXTENSION = "SELECT id FROM t WHERE '10.0.0.1'::INET = '10.0.0.2'::INET"


def test_each_source_refuses_in_its_own_words(tmp_path):
    """What an extension DuckDB has not loaded does, a view that is not read, and what the other of the two is refused for."""
    lite, file = _adapter("sqlite", tmp_path, read_only=False), _adapter("duckdb", tmp_path, read_only=False)
    with pytest.raises(duckdb.CatalogException, match="inet extension"):  # DuckDB's own words, over files alone
        lite.execute(NEEDS_AN_EXTENSION)
    with pytest.raises(duckdb.CatalogException, match="inet extension"):  # the statement itself says it: it can be written without
        file.execute(NEEDS_AN_EXTENSION)
    with pytest.raises(StatementRefused, match="it makes a view or a macro") as refused:
        lite.execute("CREATE VIEW w AS SELECT 1 AS id")
    assert not isinstance(refused.value, OutsideTheSource)
    for send in (file.execute, file.execute_arrow):
        with pytest.raises(OutsideTheSource) as outside:
            send("SELECT id FROM v")
        assert str(outside.value) == NOT_A_PLAIN_TABLE and not isinstance(outside.value, StatementRefused)
        with pytest.raises(OutsideTheSource) as outside:
            send("SELECT id FROM t WHERE id IN (SELECT 1 FROM 'there.csv')")
        assert str(outside.value) == OUTSIDE_THE_FILE
    assert lite.execute("SELECT id FROM v") == file.execute("SELECT id FROM t") == [(1,)]

"""Each column an INSERT writes is held to the grant, the deny and the mask, as an UPDATE's SET target is.

An INSERT names the columns it writes in a list of bare names, not column references, so no check of a column read them:
`INSERT INTO claim (id, ssn) VALUES (9, 'w')`, and the same with a SELECT, were approved on every engine where ssn is
left out of the grant, denied or masked, while `UPDATE claim SET ssn = 'w' WHERE id = 1` was refused; on PostgreSQL
`INSERT INTO claim (id, Ssn)` wrote the column ssn beside a granted "Ssn", which is how PostgreSQL reads an unquoted
Ssn; an INSERT with no list, which writes every column of its table, was approved over a column the caller may not
write; and so were DuckDB's INSERT OR REPLACE, INSERT OR IGNORE and BY NAME, and MySQL's INSERT ... SET, over one.

Each name of an INSERT's column list, and each output name of a DuckDB `BY NAME` source, is now held to the grant as
the engine reads it (`identifiers.columns_read`) and to the deny and the mask, and refused with the code and the words
the UPDATE setting the same column gets. An INSERT that does not list each column it writes is refused where its table
has a column the caller may not write, or is not listed in full, in words naming the table and no column. `DEFAULT
VALUES` writes no value of its own and is held to nothing more. An upsert's conflict target and its update's SET items
are columns, and are held as any column is; the left side of a SET item, an upsert's or an UPDATE's, must be a column's
name or a parenthesised list of them. A word an engine reads as the target's column in an INSERT's RETURNING is refused
whatever the source reads, as it is with a VALUES source.

The live cases run each statement on PostgreSQL (the server MNEMIQ_TEST_PG_KEYS_DSN names, `tests/pg_server.py`), on
DuckDB over that server's tables and over its own, on SQLite, and on Oracle where MNEMIQ_ORACLE_TEST_DSN is set: a
refused one leaves its table as it was, and an approved one leaves it as the statement as asked does there.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from pathlib import Path

import duckdb
import pytest
from sqlglot import parse_one

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn

ORACLE_DSN = os.environ.get("MNEMIQ_ORACLE_TEST_DSN")

SCHEMA = {"claim": {"id", "ssn", "note"}, "sink": {"id", "note"}}
# What the caller may write of claim in each state: its grant, and the policy's deny or mask.
STATES = {
    "ssn ungranted": ({"claim": {"id", "note"}, "sink": {"id", "note"}}, {}),
    "ssn denied": (SCHEMA, {"denied": {("claim", "ssn")}}),
    "ssn masked": (SCHEMA, {"masked": {("claim", "ssn")}}),
}
HELD = list(STATES)


def _oracle(mapping):
    """A schema or a set of (table, column) pairs as Oracle's catalog spells an unquoted name: upper case."""
    if isinstance(mapping, dict):
        return {t.upper(): {c.upper() for c in cs} for t, cs in mapping.items()}
    return {(t.upper(), c.upper()) for t, c in mapping}


def _decide(sql, engine, grant, schema=SCHEMA, *, dialect=None, writable=None, **policy):
    if engine == "oracle":
        grant, schema = _oracle(grant), _oracle(schema)
        policy = {k: _oracle(v) for k, v in policy.items()}
    visible = {t: set(c) for t, c in grant.items()}
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(writable or visible)),
                        policy=AccessPolicy(policy_schema={t: set(c) for t, c in schema.items()}, **policy),
                        dialect=dialect or engine, target=engine, writes_enabled=True)


def _in(engine, sql):
    """`sql` with its tables spelled as the engine's catalog lists them: on Oracle, upper case."""
    return sql.replace("claim", "CLAIM").replace("sink", "SINK") if engine == "oracle" else sql


ENGINES = ["postgres", "duckdb", "sqlite", "oracle", "mysql"]

# (an INSERT naming ssn, the UPDATE setting the same spelling of it, the engines that read the INSERT)
NAMED = [
    ("INSERT INTO claim (id, ssn) VALUES (9, 'w')", "UPDATE claim SET ssn = 'w' WHERE id = 1", ENGINES),
    ("INSERT INTO claim (id, ssn) SELECT id + 10, note FROM claim", "UPDATE claim SET ssn = 'w' WHERE id = 1", ENGINES),
    ("INSERT INTO claim (ssn, id) SELECT note, id + 10 FROM sink", "UPDATE claim SET ssn = 'w' WHERE id = 1", ENGINES),
    ("INSERT INTO claim AS c (id, ssn) VALUES (9, 'w')", "UPDATE claim SET ssn = 'w' WHERE id = 1", ["postgres"]),
    ("INSERT INTO claim (id, SSN) VALUES (9, 'w')", "UPDATE claim SET SSN = 'w' WHERE id = 1", ENGINES),
    ('INSERT INTO claim (id, "SSN") VALUES (9, \'w\')', 'UPDATE claim SET "SSN" = \'w\' WHERE id = 1',
     ["duckdb", "sqlite", "oracle"]),
    ("INSERT INTO claim (id, ssn) VALUES (1, 'w') ON CONFLICT (id) DO NOTHING",
     "UPDATE claim SET ssn = 'w' WHERE id = 1", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, ssn) VALUES (1, 'w') ON CONFLICT (id) DO UPDATE SET note = excluded.note",
     "UPDATE claim SET ssn = 'w' WHERE id = 1", ["postgres", "duckdb", "sqlite"]),
    ("INSERT OR REPLACE INTO claim (id, ssn) VALUES (1, 'w')", "UPDATE claim SET ssn = 'w' WHERE id = 1",
     ["duckdb", "sqlite"]),
    ("INSERT OR IGNORE INTO claim (id, ssn) VALUES (9, 'w')", "UPDATE claim SET ssn = 'w' WHERE id = 1",
     ["duckdb", "sqlite"]),
    ("INSERT INTO claim BY NAME SELECT 9 AS id, 'w' AS ssn", "UPDATE claim SET ssn = 'w' WHERE id = 1", ["duckdb"]),
    ("INSERT INTO claim BY NAME SELECT s.id + 10 AS id, s.note AS SSN FROM sink s",
     "UPDATE claim SET SSN = 'w' WHERE id = 1", ["duckdb"]),
    ("INSERT INTO claim (id) BY NAME SELECT 9 AS id, 'w' AS ssn", "UPDATE claim SET ssn = 'w' WHERE id = 1",
     ["duckdb"]),
    ("INSERT INTO claim (id, ssn) DEFAULT VALUES", "UPDATE claim SET ssn = 'w' WHERE id = 1", ["duckdb"]),
    ("INSERT INTO claim SET id = 9, ssn = 'w'", "UPDATE claim SET ssn = 'w' WHERE id = 1", ["mysql"]),
    ("INSERT INTO claim (id, ssn) VALUES (9, 'w') ON DUPLICATE KEY UPDATE note = 'x'",
     "UPDATE claim SET ssn = 'w' WHERE id = 1", ["mysql"]),
]
NAMED_CASES = [(engine, insert, update) for insert, update, engines in NAMED for engine in engines]


def _same_refusal(insert, update):
    """`insert` refused with the code and the words `update` is refused with."""
    assert isinstance(insert, Refusal), insert.target_sql
    assert isinstance(update, Refusal), update.target_sql
    assert (insert.code, insert.message, insert.subject) == (update.code, update.message, update.subject)


@pytest.mark.parametrize("state", HELD)
@pytest.mark.parametrize("engine,insert,update", NAMED_CASES)
def test_an_insert_naming_a_column_it_may_not_write_is_refused_as_the_update_setting_it(engine, insert, update,
                                                                                       state):
    grant, policy = STATES[state]
    _same_refusal(_decide(_in(engine, insert), engine, grant, **policy),
                  _decide(_in(engine, update), engine, grant, **policy))


@pytest.mark.parametrize("engine,insert,update", NAMED_CASES)
def test_the_same_insert_is_approved_where_every_column_it_names_may_be_written(engine, insert, update):
    if engine == "mysql" and "SSN" in insert:
        pytest.skip("an engine without rules here reads a column's name as written: SSN is no column ssn")
    verdict = _decide(_in(engine, insert), engine, SCHEMA)
    assert isinstance(verdict, ApprovedWrite), verdict


# Each writes every column of claim, ssn among them, with no list naming it.
EVERY = [
    ("INSERT INTO claim VALUES (9, 'w', 'n')", ENGINES),
    ("INSERT INTO claim SELECT id + 10, note, note FROM claim", ENGINES),
    ("INSERT INTO claim (SELECT id + 10, note, note FROM claim)", ["postgres", "duckdb"]),
    ("INSERT OR REPLACE INTO claim VALUES (1, 'w', 'n')", ["duckdb", "sqlite"]),
    ("INSERT INTO claim VALUES (1, 'w', 'n') ON CONFLICT (id) DO NOTHING", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim BY NAME (SELECT 9 AS id UNION ALL BY NAME SELECT 8 AS id)", ["duckdb"]),
    ("INSERT INTO claim BY NAME SELECT 9 AS id, upper(note) FROM sink", ["duckdb"]),
]
EVERY_CASES = [(engine, sql) for sql, engines in EVERY for engine in engines]


@pytest.mark.parametrize("state", HELD)
@pytest.mark.parametrize("engine,sql", EVERY_CASES)
def test_an_insert_writing_every_column_is_refused_where_one_may_not_be_written(engine, sql, state):
    grant, policy = STATES[state]
    verdict = _decide(_in(engine, sql), engine, grant, **policy)
    table = "CLAIM" if engine == "oracle" else "claim"
    assert isinstance(verdict, Refusal), verdict.target_sql
    wanted = RefusalCode.UNKNOWN_COLUMN if state == "ssn ungranted" else RefusalCode.UNAUTHORIZED_COLUMN
    assert verdict.code is wanted and verdict.subject == table, verdict
    assert verdict.message.startswith(f"Unless an INSERT lists each column it writes, it writes every column of "
                                      f"{table!r}, and {table!r} has "), verdict.message
    assert "ssn" not in verdict.message.lower(), verdict.message  # the table is named, never the column


@pytest.mark.parametrize("engine,sql", EVERY_CASES)
def test_an_insert_writing_every_column_is_approved_where_each_may_be_written(engine, sql):
    verdict = _decide(_in(engine, sql), engine, SCHEMA)
    assert isinstance(verdict, ApprovedWrite), verdict


@pytest.mark.parametrize("engine", ["postgres", "duckdb", "sqlite"])
def test_an_insert_writing_every_column_of_a_table_not_listed_in_full_is_refused(engine):
    """Where the decider is told only the grant's columns of a table, a column the grant leaves out cannot be ruled
    out, as for a NATURAL join over it."""
    visible = {"claim": {"id", "ssn", "note"}}
    verdict = decide_write("INSERT INTO claim VALUES (9, 'w', 'n')", visible, GrantSet(frozenset(visible),
                           writable=frozenset(visible)), policy=AccessPolicy(), dialect=engine, writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert "or is not listed in full" in verdict.message, verdict.message
    listed = decide_write("INSERT INTO claim (id, ssn, note) VALUES (9, 'w', 'n')", visible,
                          GrantSet(frozenset(visible), writable=frozenset(visible)), policy=AccessPolicy(),
                          dialect=engine, writes_enabled=True)
    assert isinstance(listed, ApprovedWrite), listed


@pytest.mark.parametrize("state", HELD)
@pytest.mark.parametrize("engine,sql", [
    ("postgres", "INSERT INTO claim DEFAULT VALUES"),
    ("duckdb", "INSERT INTO claim DEFAULT VALUES"),
    ("sqlite", "INSERT INTO claim DEFAULT VALUES"),
    ("postgres", "INSERT INTO claim (id, note) VALUES (9, 'w')"),
    ("oracle", "INSERT INTO CLAIM (id, note) VALUES (9, 'w')"),
    ("sqlite", "INSERT OR REPLACE INTO claim (id, note) VALUES (1, 'w')"),
    ("duckdb", "INSERT INTO claim BY NAME SELECT 9 AS id, 'w' AS note"),
    ("postgres", "INSERT INTO claim (id, note) VALUES (1, 'w') ON CONFLICT (id) DO UPDATE SET note = excluded.note"),
    ("mysql", "INSERT INTO claim SET id = 9, note = 'w'"),
])
def test_an_insert_writing_no_column_it_may_not_write_is_approved(engine, sql, state):
    """Each column a list leaves out takes its default, as every column does under DEFAULT VALUES: no value of the
    statement's own."""
    grant, policy = STATES[state]
    verdict = _decide(sql, engine, grant, **policy)
    assert isinstance(verdict, ApprovedWrite), verdict


# --- the name as the engine reads it -------------------------------------------------------------------------------

TWIN = {"claim": {"id", "Ssn", "ssn", "note"}, "sink": {"id", "note"}}
SSN_GRANTED = {"claim": {"id", "Ssn", "note"}, "sink": {"id", "note"}}  # "Ssn" granted, its twin ssn left out
TWIN_GRANTED = {"claim": {"id", "ssn", "note"}, "sink": {"id", "note"}}  # ssn granted, "Ssn" left out


@pytest.mark.parametrize("dialect", ["postgres", "duckdb"])
@pytest.mark.parametrize("spelled", ["Ssn", "SSN", "ssn"])
def test_on_postgresql_an_unquoted_name_writes_the_column_it_folds_to(spelled, dialect):
    """PostgreSQL reads an unquoted Ssn, SSN or ssn as ssn, never "Ssn": with "Ssn" granted and ssn left out, the INSERT
    naming it is refused as the UPDATE setting it is, decided as written in PostgreSQL or in DuckDB; written quoted as
    the granted column, it is approved."""
    insert = _decide(f"INSERT INTO claim (id, {spelled}) VALUES (9, 'w')", "postgres", SSN_GRANTED, TWIN,
                     dialect=dialect)
    update = _decide(f"UPDATE claim SET {spelled} = 'w' WHERE id = 1", "postgres", SSN_GRANTED, TWIN, dialect=dialect)
    _same_refusal(insert, update)
    quoted = _decide('INSERT INTO claim (id, "Ssn") VALUES (9, \'w\')', "postgres", SSN_GRANTED, TWIN)
    assert isinstance(quoted, ApprovedWrite), quoted


def test_on_postgresql_the_refusal_says_how_to_write_the_granted_column():
    verdict = _decide("INSERT INTO claim (id, Ssn) VALUES (9, 'w')", "postgres", SSN_GRANTED, TWIN)
    assert verdict.message == ("Ssn is read by PostgreSQL as 'ssn', and the column is listed as 'Ssn' on 'claim'. "
                               'Write it as listed: "Ssn".'), verdict.message


@pytest.mark.parametrize("sql", [
    'INSERT INTO claim (id, "Ssn") VALUES (9, \'w\')',
    'INSERT INTO claim (id, "Ssn") VALUES (1, \'w\') ON CONFLICT (ssn) DO NOTHING',
    'INSERT INTO claim (id, "Ssn") SELECT id + 10, note FROM sink',
])
def test_on_postgresql_a_quoted_name_writes_the_column_of_that_case_alone(sql):
    """With ssn granted and "Ssn" left out, a quoted "Ssn" is refused and an unquoted Ssn, which is ssn, approved."""
    verdict = _decide(sql, "postgres", TWIN_GRANTED, TWIN)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.subject == "Ssn", verdict
    bare = _decide(sql.replace('"Ssn"', "Ssn"), "postgres", TWIN_GRANTED, TWIN)
    assert isinstance(bare, ApprovedWrite), bare


@pytest.mark.parametrize("state", ['"Ssn" denied', '"Ssn" masked'])
def test_on_postgresql_an_unquoted_name_is_held_to_the_policy_of_the_column_it_folds_to(state):
    """The policy denies or masks ssn: an unquoted Ssn, which is ssn, is refused as the UPDATE setting it is."""
    kind = "denied" if "denied" in state else "masked"
    policy = {kind: {("claim", "ssn")}}
    grant = {"claim": {"id", "ssn", "note"}, "sink": {"id", "note"}}
    schema = {"claim": {"id", "ssn", "note"}, "sink": {"id", "note"}}
    _same_refusal(_decide("INSERT INTO claim (id, Ssn) VALUES (9, 'w')", "postgres", grant, schema, **policy),
                  _decide("UPDATE claim SET Ssn = 'w' WHERE id = 1", "postgres", grant, schema, **policy))


ORACLE_TWIN = {"CLAIM": {"ID", "Ssn", "SSN", "NOTE"}}


@pytest.mark.parametrize("spelled,granted,refused", [
    ("ssn", {"ID", "Ssn", "NOTE"}, True),  # read as SSN, left out
    ("Ssn", {"ID", "Ssn", "NOTE"}, True),
    ('"Ssn"', {"ID", "Ssn", "NOTE"}, False),
    ("ssn", {"ID", "SSN", "NOTE"}, False),
    ('"Ssn"', {"ID", "SSN", "NOTE"}, True),
    ('"ssn"', {"ID", "SSN", "NOTE"}, True),  # a column stored as ssn, which the table has none of
])
def test_on_oracle_a_name_writes_the_column_oracle_folds_it_to(spelled, granted, refused):
    grant = {"CLAIM": granted}
    insert = decide_write(f"INSERT INTO CLAIM (ID, {spelled}) VALUES (9, 'w')", grant,
                          GrantSet(frozenset(grant), writable=frozenset(grant)),
                          policy=AccessPolicy(policy_schema=ORACLE_TWIN), dialect="oracle", writes_enabled=True)
    update = decide_write(f"UPDATE CLAIM SET {spelled} = 'w' WHERE ID = 1", grant,
                          GrantSet(frozenset(grant), writable=frozenset(grant)),
                          policy=AccessPolicy(policy_schema=ORACLE_TWIN), dialect="oracle", writes_enabled=True)
    if refused:
        _same_refusal(insert, update)
    else:
        assert isinstance(insert, ApprovedWrite), insert


@pytest.mark.parametrize("name", ["\u1fb3N", "\u24d0N"])
def test_on_oracle_an_unquoted_name_whose_folding_is_not_known_writes_no_column(name):
    """A letter Oracle's folding of which was not measured (a Greek letter with a subscript iota, a circled letter) in
    an unquoted name: which column Oracle writes cannot be told, so the INSERT is refused as the UPDATE setting it is,
    though a column of that very spelling is granted; quoted, it is that column, and approved."""
    grant = {"CLAIM": {"ID", name, "NOTE"}}  # as listed: `_decide`'s upper-casing would change the name itself

    def decided(sql):
        return decide_write(sql, grant, GrantSet(frozenset(grant), writable=frozenset(grant)),
                            policy=AccessPolicy(policy_schema=grant), dialect="oracle", writes_enabled=True)

    insert = decided(f"INSERT INTO CLAIM (ID, {name}) VALUES (1, 'x')")
    assert isinstance(insert, Refusal), insert
    _same_refusal(insert, decided(f"UPDATE CLAIM SET {name} = 'x' WHERE ID = 1"))
    quoted = decided(f'INSERT INTO CLAIM (ID, "{name}") VALUES (1, \'x\')')
    assert isinstance(quoted, ApprovedWrite), quoted


@pytest.mark.parametrize("kind", ["denied", "masked"])
def test_on_oracle_a_name_is_held_to_the_policy_of_the_column_oracle_looks_it_up_by(kind):
    """Oracle folds the long s to S, so an unquoted ſſN is the column SSN: held to SSN's deny or mask, as the UPDATE
    setting it is."""
    grant = {"CLAIM": {"ID", "SSN", "NOTE"}}

    def decided(sql):
        return decide_write(sql, grant, GrantSet(frozenset(grant), writable=frozenset(grant)),
                            policy=AccessPolicy(policy_schema=grant, **{kind: {("CLAIM", "SSN")}}), dialect="oracle",
                            writes_enabled=True)

    _same_refusal(decided("INSERT INTO CLAIM (ID, \u017f\u017fN) VALUES (9, 'w')"),
                  decided("UPDATE CLAIM SET \u017f\u017fN = 'w' WHERE ID = 1"))


def test_a_masked_column_is_not_written_whoever_asks_about_it():
    """The check of an INSERT's columns refuses a masked one as a denied one by itself, and not only where the write
    decider has made every masked column a denied one."""
    from mnemiq.sql.cls import check_written_cls

    policy = AccessPolicy(masked={("claim", "ssn")}, policy_schema=SCHEMA)
    for sql in ("INSERT INTO claim (id, ssn) VALUES (9, 'w')", "INSERT INTO claim VALUES (9, 'w', 'n')"):
        refused = check_written_cls(parse_one(sql, read="postgres"), policy, "postgres")
        assert refused is not None and refused.code is RefusalCode.UNAUTHORIZED_COLUMN, (sql, refused)
    assert check_written_cls(parse_one("INSERT INTO claim (id, note) VALUES (9, 'w')", read="postgres"), policy,
                             "postgres") is None


@pytest.mark.parametrize("state", HELD)
@pytest.mark.parametrize("insert", ["INSERT INTO pg.claim (id, ssn) VALUES (9, 'w')",
                                    "INSERT INTO pg.claim VALUES (9, 'w', 'n')"])
def test_in_a_federation_the_columns_an_insert_writes_are_held_as_on_a_single_source(insert, state):
    grant, policy = STATES[state]
    keyed = {f"pg.{t}": set(c) for t, c in grant.items()}
    held = {k: {(f"pg.{t}", c) for t, c in v} for k, v in policy.items()}

    def decided(sql):
        return decide_write(sql, keyed, GrantSet(frozenset(keyed), writable=frozenset(keyed)),
                            policy=AccessPolicy(policy_schema={f"pg.{t}": set(c) for t, c in SCHEMA.items()}, **held),
                            dialect="duckdb", writes_enabled=True, registry={"pg": "public"})

    verdict = decided(insert)
    assert isinstance(verdict, Refusal), verdict.target_sql
    if "(id, ssn)" in insert:
        _same_refusal(verdict, decided("UPDATE pg.claim SET ssn = 'w' WHERE id = 1"))
    else:
        assert verdict.subject == "pg.claim", verdict
    granted = decided("INSERT INTO pg.claim (id, note) VALUES (9, 'w')")
    assert isinstance(granted, ApprovedWrite), granted


# A source of constants reads no table, and a plain INSERT does not read its target: the columns its conflict target
# and its RETURNING read of the target are held all the same. Each with the UPDATE setting the same spelling.
TARGET_CLAUSES = [
    ("INSERT INTO claim (id, note) SELECT 1, 'x' ON CONFLICT (ssn) DO NOTHING", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, note) SELECT 1, 'x' RETURNING ssn", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, note) SELECT 1, 'x' RETURNING claim.ssn", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, note) SELECT 1, 'x' RETURNING upper(ssn)", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, note) SELECT id, note FROM sink ON CONFLICT (ssn) DO NOTHING",
     ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, note) SELECT id, note FROM sink RETURNING ssn", ["postgres", "duckdb", "sqlite"]),
    ("INSERT INTO claim (id, note) VALUES (1, 'x') RETURNING ssn", ["postgres", "duckdb", "sqlite"]),
]


@pytest.mark.parametrize("state", HELD)
@pytest.mark.parametrize("engine,insert", [(e, i) for i, engines in TARGET_CLAUSES for e in engines])
def test_the_columns_an_insert_s_own_clauses_read_of_its_target_are_held_whatever_its_source_reads(engine, insert,
                                                                                                  state):
    grant, policy = STATES[state]
    _same_refusal(_decide(insert, engine, grant, **policy),
                  _decide("UPDATE claim SET ssn = 'w' WHERE id = 1", engine, grant, **policy))


@pytest.mark.parametrize("engine,insert", [(e, i) for i, engines in TARGET_CLAUSES for e in engines])
def test_the_same_clauses_are_approved_where_every_column_may_be_written(engine, insert):
    verdict = _decide(insert, engine, SCHEMA)
    assert isinstance(verdict, ApprovedWrite), verdict


@pytest.mark.parametrize("state", HELD)
@pytest.mark.parametrize("source", ["SELECT 1, 'x'", "VALUES (1, 'x')", "SELECT id, note FROM sink"])
def test_a_named_conflict_constraint_names_no_column_and_is_approved(source, state):
    """ON CONFLICT ON CONSTRAINT names no column: the row it adds writes only the listed, granted columns, and whether
    it meets a row says no more than the unique violation an INSERT without it raises."""
    grant, policy = STATES[state]
    verdict = _decide(f"INSERT INTO claim (id, note) {source} ON CONFLICT ON CONSTRAINT claim_ssn_key DO NOTHING",
                      "postgres", grant, **policy)
    assert isinstance(verdict, ApprovedWrite), verdict


# DuckDB names a set operation's outputs by its first branch, and by every branch where it matches them by name
# (measured on DuckDB 1.5.4).
@pytest.mark.parametrize("insert,writes_ssn", [
    ("INSERT INTO claim BY NAME (SELECT 9 AS id, 'n' AS note UNION ALL SELECT 8, 'm')", False),
    ("INSERT INTO claim BY NAME (SELECT 9 AS id, 'n' AS note UNION ALL SELECT 8 AS x, 'm' AS ssn)", False),
    ("INSERT INTO claim BY NAME ((SELECT 9 AS id) UNION ALL (SELECT 8 AS ssn))", False),
    ("INSERT INTO claim BY NAME (SELECT 9 AS id, 's' AS ssn UNION ALL SELECT 8, 'm')", True),
    ("INSERT INTO claim BY NAME (SELECT 9 AS id UNION ALL BY NAME SELECT 's' AS ssn)", True),
    ("INSERT INTO claim BY NAME (SELECT 9 AS id UNION ALL BY NAME SELECT 'n' AS note)", True),  # every column
])
@pytest.mark.parametrize("state", HELD)
def test_by_name_over_a_set_operation_writes_its_first_branch_s_names(insert, writes_ssn, state):
    grant, policy = STATES[state]
    verdict = _decide(insert, "duckdb", grant, **policy)
    assert isinstance(verdict, Refusal) is writes_ssn, verdict
    assert isinstance(_decide(insert, "duckdb", SCHEMA), ApprovedWrite)


@pytest.mark.parametrize("engine", ["duckdb", "sqlite"])
@pytest.mark.parametrize("granted", [{"id", "Ssn", "note"}, {"id", "ssn", "note"}])
@pytest.mark.parametrize("spelled", ["ssn", '"Ssn"', "SSN"])
def test_on_an_engine_that_reads_every_spelling_alike_two_columns_alike_are_the_engine_s_choice(engine, granted,
                                                                                                spelled):
    """DuckDB and SQLite read `ssn` and `"Ssn"` alike, so with both listed which one an INSERT writes cannot be told:
    refused as the UPDATE setting it is, whichever of the two is granted."""
    grant = {"claim": set(granted), "sink": {"id", "note"}}
    insert = _decide(f"INSERT INTO claim (id, {spelled}) VALUES (9, 'w')", engine, grant, TWIN)
    update = _decide(f"UPDATE claim SET {spelled} = 'w' WHERE id = 1", engine, grant, TWIN)
    _same_refusal(insert, update)
    assert "cannot be told" in insert.message, insert.message


# --- a column added at the source after the snapshot ------------------------------------------------------------------

class _Inventory:
    """A source standing in for one whose catalogue says what each table holds now: `columns` by table, or `fault` raised
    when asked; every proof is accepted. Counts the times it is asked."""

    dialect = "duckdb"

    def __init__(self, columns=None, fault=None):
        self.columns, self.fault, self.asked = columns or {}, fault, 0

    def list_columns(self):
        self.asked += 1
        if self.fault is not None:
            raise self.fault
        return [(t, c, "text") for t, cs in self.columns.items() for c in cs]

    def execute(self, sql, timeout_s=None):
        return []


class _Unlisted:
    """A source that runs the statement but cannot list its columns."""

    dialect = "duckdb"

    def execute(self, sql, timeout_s=None):
        return []


SNAPSHOT = {"claim": {"id", "note"}, "sink": {"id", "note"}}  # what the snapshot lists, before ssn was added
EVERY_COLUMN = ["INSERT INTO claim VALUES (9, 'n9', 'w')", "INSERT INTO claim SELECT id + 10, note, 'w' FROM claim",
                "INSERT INTO claim VALUES (9, 'n9')", "INSERT INTO claim BY NAME SELECT 9 AS id, upper('n') FROM sink"]


def _decide_on(sql, source, grant=SNAPSHOT):
    visible = {t: set(c) for t, c in grant.items()}
    return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                        policy=AccessPolicy(policy_schema={t: set(c) for t, c in grant.items()}), adapter=source,
                        dialect="duckdb", writes_enabled=True)


@pytest.mark.parametrize("sql", EVERY_COLUMN)
def test_an_insert_writing_every_column_is_held_to_the_columns_the_source_holds_now(sql):
    """The snapshot lists claim(id, note); the source's claim has gained ssn, which no grant lists: an INSERT that does
    not list its columns writes it, and is refused as one writing a column the grant leaves out."""
    source = _Inventory({"claim": ["id", "note", "ssn"], "sink": ["id", "note"]})
    verdict = _decide_on(sql, source)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.message.startswith("Unless an INSERT lists each column it writes"), verdict.message
    assert verdict.subject == "claim" and "ssn" not in verdict.message, verdict
    assert source.asked == 1, "asked again for the statement as rendered"
    same = _Inventory({"claim": ["id", "note"], "sink": ["id", "note"]})
    assert isinstance(_decide_on(sql, same), ApprovedWrite) or sql.endswith("VALUES (9, 'n9')")
    assert same.asked == 1, "asked again for the statement as rendered: its answer is the one the first decision read"


def test_an_insert_listing_its_columns_asks_the_source_nothing():
    source = _Unlisted()
    assert isinstance(_decide_on("INSERT INTO claim (id, note) VALUES (9, 'n9')", source), ApprovedWrite)


@pytest.mark.parametrize("source,code", [
    (_Unlisted(), RefusalCode.UNKNOWN_COLUMN),
    (_Inventory({"sink": ["id", "note"]}), RefusalCode.UNKNOWN_COLUMN),  # lists no column of claim
    (_Inventory(fault=PermissionError("permission denied for schema")), RefusalCode.UNKNOWN_COLUMN),
    (_Inventory(fault=ConnectionError("down")), RefusalCode.SOURCE_UNAVAILABLE),
], ids=["cannot list", "lists none of the table", "refuses the question", "does not answer"])
def test_an_insert_writing_every_column_is_refused_where_the_source_cannot_say_which_it_holds(source, code, caplog):
    """An outage (the source did not answer, as `prove.source_did_not_answer` reads a fault) is refused as one, its fault
    logged for the operator; any other failure to say which columns the table holds is refused saying to list them,
    and logged too."""
    with caplog.at_level("WARNING", logger="mnemiq.sql.decide_write"):
        verdict = _decide_on("INSERT INTO claim VALUES (9, 'n9', 'w')", source)
    assert isinstance(verdict, Refusal) and verdict.code is code, verdict
    assert verdict.subject in ("claim", None) and "ssn" not in verdict.message, verdict
    if code is RefusalCode.UNKNOWN_COLUMN:
        assert verdict.message.endswith("List the columns it writes."), verdict.message
    assert [r for r in caplog.records if r.name == "mnemiq.sql.decide_write" and "claim" in r.getMessage()
            or "which columns" in r.getMessage()], caplog.records


@pytest.mark.parametrize("dialect,listed,target", [
    ("postgres", "Claim", "claim"),  # a table created as "Claim" is no stand-in for claim
    ("postgres", "claim", '"Claim"'),
    ("oracle", "Claim", "CLAIM"),
])
def test_only_the_table_the_engine_reads_answers_for_it(dialect, listed, target):
    """Where quoting keeps case, the source's listing of a table differing from the target in case alone says nothing
    about the target: refused as a source listing none of it."""
    key = target.strip('"')
    grant = {key: {"id", "note"} if dialect != "oracle" else {"ID", "NOTE"}}
    source = _Inventory({listed: sorted(grant[key])})
    verdict = decide_write(f"INSERT INTO {target} VALUES (9, 'n9')", grant, GrantSet(frozenset(grant),
                           writable=frozenset(grant)), policy=AccessPolicy(policy_schema=grant), adapter=source,
                           dialect=dialect, writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.message.startswith(f"Which columns {key!r} holds now could not be read"), verdict.message
    same = decide_write(f"INSERT INTO {target} VALUES (9, 'n9')", grant, GrantSet(frozenset(grant),
                        writable=frozenset(grant)), policy=AccessPolicy(policy_schema=grant),
                        adapter=_Inventory({key: sorted(grant[key])}), dialect=dialect, writes_enabled=True)
    assert isinstance(same, ApprovedWrite), same


# --- every column an INSERT's own clauses name is a column of the target --------------------------------------------

WHOLE_ROW = {
    "duckdb": ["RETURNING claim", "RETURNING length(claim::VARCHAR)", "RETURNING to_json(claim)",
               "RETURNING ascii(substr(claim::VARCHAR, 25, 1))"],
    "postgres": ["RETURNING claim", "RETURNING length(claim::text)", "RETURNING to_json(claim)",
                 "RETURNING length(row_to_json(claim)::text)"],
}
CONSTANT_SOURCES = ["SELECT 1, 'x'", "WITH s AS (SELECT 1 AS a, 'x' AS b) SELECT a, b FROM s",
                    "SELECT a, b FROM (SELECT 1 AS a, 'x' AS b) AS d", "VALUES (1, 'x')"]


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
@pytest.mark.parametrize("source", CONSTANT_SOURCES)
@pytest.mark.parametrize("engine,verb,returning", [(e, v, r) for e, shapes in WHOLE_ROW.items()
                                                   for v in (("INSERT", "INSERT OR REPLACE") if e == "duckdb"
                                                             else ("INSERT",)) for r in shapes])
def test_a_reference_to_the_whole_row_written_is_refused_as_in_an_update(engine, verb, returning, source, state):
    """A RETURNING reading the whole row written or replaced reads every column of it, the held one too: a reference to
    the target that is no column of it is refused, whatever the source reads and whatever the grant holds, in the
    words the UPDATE returning the same is refused with."""
    grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
    insert = _decide(f"{verb} INTO claim (id, note) {source} {returning}", engine, grant, **policy)
    update = _decide(f"UPDATE claim SET note = 'w' WHERE id = 1 {returning}", engine, grant, **policy)
    assert isinstance(insert, Refusal), insert.target_sql
    if (source.startswith("WITH") and engine == "postgres" and policy) or "row_to_json" in returning:
        return  # refused first for another reason: a WITH under a policy on PostgreSQL; a call not modelled (the INSERT
        # meets the call check before the row's, the UPDATE after it)
    _same_refusal(insert, update)
    assert insert.subject == "claim", insert


@pytest.mark.parametrize("engine", ["postgres", "duckdb", "sqlite"])
@pytest.mark.parametrize("sql", [
    "INSERT INTO claim (id, note) SELECT 1, 'x' RETURNING ssn",
    "INSERT INTO claim (id, note) SELECT 1, 'x' RETURNING upper(ssn)",
    "INSERT INTO claim (id, note) SELECT 1, 'x' ON CONFLICT (ssn) DO NOTHING",
    "INSERT INTO claim (id, note) SELECT 1, 'x' RETURNING zzz",
])
def test_a_name_the_snapshot_does_not_know_in_an_insert_s_own_clauses_is_refused(engine, sql):
    """The snapshot lists claim(id, note) in full: ssn, added at the source since, is no column the decider knows, and
    a RETURNING or a conflict target naming it is refused as the UPDATE returning it is."""
    snapshot = {"claim": {"id", "note"}, "sink": {"id", "note"}}
    name = "zzz" if "zzz" in sql else "ssn"
    _same_refusal(_decide(sql, engine, snapshot, snapshot),
                  _decide(f"UPDATE claim SET note = 'w' WHERE id = 1 RETURNING {name}", engine, snapshot, snapshot))


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
@pytest.mark.parametrize("source", ["SELECT 1, 'x'", "VALUES (1, 'x')"])
def test_a_lambda_s_own_parameter_in_a_returning_is_no_column(source, state):
    """A RETURNING whose lambda names its own parameter names no column for it: only the target's columns it reads are
    held, here the granted id."""
    grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
    verdict = _decide(f"INSERT INTO claim (id, note) {source} RETURNING list_transform([1, 2], x -> x + id)",
                      "duckdb", grant, **policy)
    assert isinstance(verdict, ApprovedWrite), verdict


# A query inside an INSERT's own clauses reads the row written or met through outer references: refused whole. A
# VALUES list is a query there too, though sqlglot builds it as no query where it stands bare in EXISTS, IN or ARRAY.
CLAUSE_QUERIES = {
    "postgres": ["RETURNING (SELECT ssn)", "RETURNING (SELECT claim.ssn)", "RETURNING (SELECT claim::text)",
                 "RETURNING (SELECT zzz)", "RETURNING (SELECT max(id) FROM sink)", "RETURNING id, (SELECT 1)",
                 "RETURNING EXISTS (VALUES (1))", "RETURNING EXISTS (VALUES (note))", "RETURNING 1 IN (VALUES (1))",
                 "RETURNING ARRAY(VALUES (1))"],
    "duckdb": ["RETURNING (SELECT ssn)", "RETURNING (SELECT claim.ssn)", "RETURNING (SELECT claim::VARCHAR)",
               "RETURNING (SELECT zzz)", "RETURNING (SELECT max(id) FROM sink)", "RETURNING EXISTS (VALUES (1))",
               "RETURNING 1 IN (VALUES (1))"],
    "sqlite": ["RETURNING (SELECT ssn)", "RETURNING (SELECT claim.ssn)", "RETURNING (SELECT zzz)",
               "RETURNING (SELECT max(id) FROM sink)", "RETURNING EXISTS (VALUES (1))", "RETURNING 1 IN (VALUES (1))"],
}


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
@pytest.mark.parametrize("source", ["SELECT 7, 'x'", "VALUES (7, 'x')"])
@pytest.mark.parametrize("engine,returning", [(e, r) for e, shapes in CLAUSE_QUERIES.items() for r in shapes])
def test_a_query_inside_an_insert_s_returning_is_refused_whole(engine, returning, source, state):
    """An INSERT's own clauses are held as one: a query in its RETURNING reads the row written through a reference no
    check of the query's own binds where the source reads no table, so it is refused, whatever it names -- by the
    check of the INSERT's own clauses, or before it where the statement's scopes cannot be read (a VALUES source, a
    query over a table)."""
    grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
    verdict = _decide(f"INSERT INTO claim (id, note) {source} {returning}", engine, grant, **policy)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert verdict.subject in ("RETURNING", None) and "ssn" not in verdict.message, verdict
    if source.startswith("SELECT") and "FROM" not in returning:
        assert verdict.subject == "RETURNING", verdict  # what only the check of the own clauses refused


@pytest.mark.parametrize("engine,sql,place", [
    ("postgres", "INSERT INTO claim (id, note) SELECT 7, 'x' ON CONFLICT (id) DO UPDATE SET note = (SELECT note FROM "
                 "sink LIMIT 1)", "ON CONFLICT clause"),
    ("postgres", "INSERT INTO claim (id, note) SELECT 7, 'x' ON CONFLICT (id) DO UPDATE SET note = 'y' WHERE EXISTS "
                 "(SELECT 1 FROM sink)", "ON CONFLICT clause"),
    ("postgres", "INSERT INTO claim (id, note) SELECT 7, 'x' ON CONFLICT (id) DO UPDATE SET note = (SELECT 'z')",
     "ON CONFLICT clause"),
    ("postgres", "INSERT INTO claim (id, note) SELECT 7, 'x' ON CONFLICT (id) DO UPDATE SET note = 'y' WHERE EXISTS "
                 "(VALUES (1))", "ON CONFLICT clause"),
    ("mysql", "INSERT INTO claim (id, note) VALUES (7, 'x') ON DUPLICATE KEY UPDATE note = (SELECT max(note) FROM sink)",
     "ON CONFLICT clause"),  # refused first where the statement's scopes cannot be read, naming the clause so
    ("mysql", "INSERT INTO claim (id, note) SELECT 7, 'x' ON DUPLICATE KEY UPDATE note = (SELECT 'z')",
     "ON DUPLICATE KEY UPDATE"),
])
def test_a_query_inside_an_insert_s_upsert_is_refused_whole(engine, sql, place):
    verdict = _decide(sql, engine, SCHEMA)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, verdict
    assert verdict.subject == place, verdict


def test_mysql_s_values_call_in_an_upsert_is_no_values_list():
    """`VALUES(note)` in ON DUPLICATE KEY UPDATE reads the value the row would have inserted: a call, not a query."""
    from mnemiq.sql.scope import insert_clause_query

    for source in ["SELECT 7, 'x'", "VALUES (7, 'x')"]:
        tree = parse_one(f"INSERT INTO claim (id, note) {source} ON DUPLICATE KEY UPDATE note = VALUES(note)",
                         read="mysql")
        assert insert_clause_query(tree) is None, tree.sql(dialect="mysql")


# A set operation's ORDER BY and LIMIT hang on the operation, outside each SELECT: they are its source's, and name its
# output columns (here `a` and `b`, no column of the target).
UNION_SOURCES = [
    "INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM sink UNION ALL SELECT id, note FROM sink ORDER BY a",
    "INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM sink UNION ALL SELECT id, note FROM sink ORDER BY b "
    "LIMIT 5",
    "INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM sink EXCEPT SELECT id, note FROM sink ORDER BY a",
    "INSERT INTO claim (id, note) (SELECT id AS a, note AS b FROM sink UNION SELECT id, note FROM sink) ORDER BY 1",
    "INSERT INTO claim (id, note) SELECT id, note FROM sink UNION ALL SELECT id, note FROM sink ORDER BY id",
]


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
@pytest.mark.parametrize("engine", ["postgres", "duckdb", "sqlite", "mysql"])
@pytest.mark.parametrize("sql", UNION_SOURCES)
def test_a_set_operation_s_order_by_in_the_source_is_the_source_s(sql, engine, state):
    grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
    verdict = _decide(sql, engine, grant, **policy)
    assert isinstance(verdict, ApprovedWrite), verdict


@pytest.mark.parametrize("state", HELD)
def test_by_name_over_a_set_operation_with_an_order_by_is_held_to_its_first_branch_s_names(state):
    grant, policy = STATES[state]
    granted = "INSERT INTO claim BY NAME (SELECT id, note FROM sink UNION ALL SELECT id, note FROM sink ORDER BY id)"
    assert isinstance(_decide(granted, "duckdb", grant, **policy), ApprovedWrite)
    held = "INSERT INTO claim BY NAME (SELECT id, note AS ssn FROM sink UNION ALL SELECT id, note FROM sink ORDER BY id)"
    assert isinstance(_decide(held, "duckdb", grant, **policy), Refusal)


# Oracle too reads a set operation's ORDER BY, LIMIT and FETCH as its source's, by the operation's own output names.
ORACLE_UNION_SOURCES = [
    "INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM sink UNION ALL SELECT id, note FROM sink ORDER BY a",
    "INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM sink UNION ALL SELECT id, note FROM sink ORDER BY a "
    "FETCH FIRST 1 ROWS ONLY",
    "INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM sink MINUS SELECT id, note FROM sink ORDER BY b",
    "WITH c AS (SELECT id, note FROM sink) INSERT INTO claim (id, note) SELECT id AS a, note AS b FROM c UNION ALL "
    "SELECT id, note FROM c ORDER BY a",
]


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
@pytest.mark.parametrize("sql", ORACLE_UNION_SOURCES)
def test_on_oracle_a_set_operation_s_order_by_in_the_source_is_the_source_s(sql, state):
    grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
    verdict = _decide(_in("oracle", sql), "oracle", grant, **policy)
    assert isinstance(verdict, ApprovedWrite), verdict


# --- the left side of a SET item ---------------------------------------------------------------------------------------

# Each SET item's left side, an UPDATE's or an upsert's, is no column's name: SQLite takes a quoted string there as the
# column of that name, which the parse reads as a string, so no check of a column read it (measured on SQLite 3.50.4:
# each wrote ssn). Refused on every engine, whatever the grant says, as what it sets cannot be told.
UPDATE_NOT_A_COLUMN = [("UPDATE claim SET 'ssn' = 'w' WHERE id = 1", "'ssn'"),
                       ("UPDATE claim SET ('ssn') = ('w') WHERE id = 1", "('ssn')"),
                       ("UPDATE claim SET ('ssn', note) = ('w', 'x') WHERE id = 1", "('ssn', note)"),
                       ("UPDATE claim SET note = 'x', 'ssn' = 'w' WHERE id = 1", "'ssn'"),
                       ("UPDATE claim SET claim.'ssn' = 'w' WHERE id = 1", "claim.'ssn'"),
                       ("UPDATE claim SET 'note' = 'w' WHERE id = 1", "'note'")]
UPSERT = "INSERT INTO claim (id, note) {source} ON CONFLICT (id) DO UPDATE SET "
SET_NOT_A_COLUMN = [
    *((engine, sql, left) for sql, left in UPDATE_NOT_A_COLUMN for engine in ENGINES),
    *((engine, UPSERT.format(source=source) + items, left) for engine in ["postgres", "duckdb", "sqlite"]
      for source in ["VALUES (7, 'x')", "SELECT 7, 'x'"]
      for items, left in [("'ssn' = 'w'", "'ssn'"), ("('ssn') = ('w')", "('ssn')"), ("note = 'y', 'ssn' = 'w'", "'ssn'"),
                          ("'note' = 'w'", "'note'")]),
    ("mysql", "INSERT INTO claim (id, note) VALUES (7, 'x') ON DUPLICATE KEY UPDATE 'ssn' = 'w'", "'ssn'"),
    ("mysql", "INSERT INTO claim (id, note) SELECT 7, 'x' ON DUPLICATE KEY UPDATE note = 'y', 'ssn' = 'w'", "'ssn'"),
]


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
@pytest.mark.parametrize("engine,sql,left", SET_NOT_A_COLUMN)
def test_a_set_item_whose_left_side_is_no_column_s_name_is_refused(engine, sql, left, state):
    grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
    verdict = _decide(_in(engine, sql), engine, grant, **policy)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.subject == _in(engine, left), verdict
    assert verdict.message.startswith("The left side of a SET item names the column it sets"), verdict.message


# The same items written as names: held as each name is, and approved where it may be written.
SET_NAMED = [
    *((engine, "UPDATE claim SET (ssn, note) = ('w', 'x') WHERE id = 1") for engine in ENGINES),
    *((engine, "UPDATE claim SET (ssn) = ('w') WHERE id = 1") for engine in ["duckdb", "sqlite", "oracle", "mysql"]),
    *((engine, UPSERT.format(source=source) + "ssn = 'w'") for engine in ["postgres", "duckdb", "sqlite"]
      for source in ["VALUES (7, 'x')", "SELECT 7, 'x'"]),
    *((engine, UPSERT.format(source="SELECT 7, 'x'") + "(note, ssn) = (excluded.note, 'w')")
      for engine in ["postgres", "duckdb", "sqlite"]),
    ("mysql", "INSERT INTO claim (id, note) SELECT 7, 'x' ON DUPLICATE KEY UPDATE note = 'y', ssn = 'w'"),
]


@pytest.mark.parametrize("engine,sql", SET_NAMED)
def test_a_set_item_naming_its_columns_is_held_as_each_name_is(engine, sql):
    for state in HELD:
        grant, policy = STATES[state]
        verdict = _decide(_in(engine, sql), engine, grant, **policy)
        assert isinstance(verdict, Refusal), (state, verdict)
        assert verdict.code in (RefusalCode.UNKNOWN_COLUMN, RefusalCode.UNAUTHORIZED_COLUMN), (state, verdict)
        assert not verdict.message.startswith("The left side of a SET item"), (state, verdict)
    verdict = _decide(_in(engine, sql), engine, SCHEMA)
    assert isinstance(verdict, ApprovedWrite), verdict


def test_a_set_item_that_is_no_assignment_or_has_a_part_that_is_no_name_is_refused():
    """Shapes no parse builds today, held all the same: an item that is no `=`, a qualifier that is no name, an empty
    list."""
    from sqlglot import exp

    from mnemiq.sql.decide_write import set_target_not_a_column

    def item_of(sql):
        tree = parse_one(sql, read="sqlite")
        return tree, (tree.args["expressions"] if isinstance(tree, exp.Update) else
                      tree.args["conflict"].args["expressions"])[0]

    for sql in ["UPDATE claim SET note = 'w' WHERE id = 1",
                "INSERT INTO claim (id, note) VALUES (7, 'x') ON CONFLICT (id) DO UPDATE SET note = 'w'"]:
        tree, item = item_of(sql)
        assert set_target_not_a_column(tree) is None
        item.replace(item.this.copy())  # the column alone, no `=`
        assert set_target_not_a_column(tree) is not None
        tree, item = item_of(sql)
        item.this.set("table", exp.Literal.string("claim"))
        assert set_target_not_a_column(tree) is not None
        tree, item = item_of(sql)
        item.set("this", exp.Tuple(expressions=[]))
        assert set_target_not_a_column(tree) is not None


def test_on_sqlite_a_set_item_naming_its_column_as_a_string_is_refused_and_nothing_is_written():
    """Run natively on SQLite each writes ssn, whose new value an upsert or an UPDATE setting `'ssn'` holds; decided,
    each is refused in every state, and nothing is sent."""
    made = _Live("sqlite")
    try:
        before = made.after(None)
        for template in ["INSERT INTO {t} (id, note) VALUES (1, 'x') ON CONFLICT (id) DO UPDATE SET 'ssn' = 'w'",
                         "INSERT INTO {t} (id, note) VALUES (1, 'x') ON CONFLICT (id) DO UPDATE SET ('ssn') = ('w')",
                         "INSERT INTO {t} (id, note) SELECT 1, 'x' WHERE 1 ON CONFLICT (id) DO UPDATE SET 'ssn' = 'w'",
                         "UPDATE {t} SET 'ssn' = 'w' WHERE id = 1"]:
            sql = template.format(t=made.t)
            asked = made.after(sql)
            assert (1, "w", "n1") in asked[0], (sql, asked)  # what the engine writes: ssn
            for kind in [*HELD, "every column granted"]:
                grant, schema, policy = _held(made, kind)
                verdict, rows = _written(made, sql, grant, schema, policy)
                assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, kind, verdict)
                assert rows == before, (sql, kind, rows)
    finally:
        made.close()


# --- a word read as the column of the row an INSERT returns ------------------------------------------------------------

# An INSERT's RETURNING reads the row written: an engine reads a bare word there as the target's column of that name
# (measured: DuckDB 1.5.4 `RETURNING current_date`, SQLite 3.50.4 `RETURNING true`), as it does in a read of the table,
# so the word is refused as the same RETURNING with a VALUES source is, whatever the source reads.
RETURNED_WORDS = [("duckdb", "current_date"), ("duckdb", "current_timestamp"), ("duckdb", "session_user"),
                  ("sqlite", "true"), ("sqlite", "false"), ("sqlite", "current_date"), ("postgres", "current_date"),
                  ("postgres", "user"), ("postgres", "current_timestamp")]


def _word_states(word):
    schema = {"claim": {"id", word, "note"}, "sink": {"id", "note"}}
    return schema, {f"{word} ungranted": ({"claim": {"id", "note"}, "sink": {"id", "note"}}, {}),
                    f"{word} denied": (schema, {"denied": {("claim", word)}}),
                    f"{word} masked": (schema, {"masked": {("claim", word)}}), "every column granted": (schema, {})}


@pytest.mark.parametrize("returning", ["RETURNING {w}", "RETURNING id, CASE WHEN {w} IS NULL THEN 1 END",
                                       "ON CONFLICT DO NOTHING RETURNING {w}"])
@pytest.mark.parametrize("source", ["SELECT 7, 'x'", "SELECT id, note FROM sink"])
@pytest.mark.parametrize("engine,word", RETURNED_WORDS)
def test_a_word_an_insert_returns_is_read_as_the_target_s_column_whatever_its_source_reads(engine, word, source,
                                                                                           returning):
    schema, states = _word_states(word)
    clause = returning.format(w=word)
    for state, (grant, policy) in states.items():
        verdict = _decide(f"INSERT INTO claim (id, note) {source} {clause}", engine, grant, schema, **policy)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.AMBIGUOUS_NILADIC_NAME, (state, verdict)
        _same_refusal(verdict, _decide(f"INSERT INTO claim (id, note) VALUES (7, 'x') {clause}", engine, grant, schema,
                                       **policy))


@pytest.mark.parametrize("engine,word", [("duckdb", "current_date"), ("sqlite", "true")])
def test_an_insert_returning_no_such_word_or_returning_nothing_is_approved(engine, word):
    """The target is read for the word only where a RETURNING reads the row written."""
    schema, states = _word_states(word)
    for state, (grant, policy) in states.items():
        for sql in ["INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING id",
                    f"INSERT INTO claim (id, note) SELECT 7, {word}"]:
            verdict = _decide(sql, engine, grant, schema, **policy)
            assert isinstance(verdict, ApprovedWrite), (state, sql, verdict)


def test_a_word_an_insert_returns_is_read_against_the_columns_the_source_holds_now():
    """The snapshot lists claim(id, note); the source's claim has gained a column current_date, which DuckDB reads
    `RETURNING current_date` as: refused, as a read of it is, though no policy lists the table."""
    grant = {"claim": {"id", "note"}}
    sql = "INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING current_date"

    def decided(source):
        return decide_write(sql, grant, GrantSet(frozenset(grant), writable=frozenset(grant)), policy=AccessPolicy(),
                            adapter=source, dialect="duckdb", writes_enabled=True)

    verdict = decided(_Inventory({"claim": ["id", "note", "current_date"]}))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.AMBIGUOUS_NILADIC_NAME, verdict
    assert isinstance(decided(_Inventory({"claim": ["id", "note"]})), ApprovedWrite)


@pytest.mark.parametrize("engine,word", [("duckdb", "current_date"), ("sqlite", "true")])
def test_each_engine_returns_the_column_a_word_names_and_the_decider_sends_nothing(engine, word):
    """Run natively, the RETURNING answers the target's column of the word's name, held or not; decided, it is refused
    in every state, and an INSERT returning id is approved and returns it."""
    schema, states = _word_states(word)
    con = duckdb.connect() if engine == "duckdb" else sqlite3.connect(":memory:", isolation_level=None)
    try:
        con.execute(f"CREATE TABLE claim (id integer PRIMARY KEY, \"{word}\" text DEFAULT 'HELD', note text)")
        con.execute("CREATE TABLE sink (id integer, note text)")
        con.execute("INSERT INTO sink VALUES (8, 'n8')")
        for sql in [f"INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING {word}",
                    f"INSERT INTO claim (id, note) SELECT id, note FROM sink RETURNING {word}",
                    f"INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING CASE WHEN {word} LIKE 'H%' THEN 1 END"]:
            con.execute("BEGIN")
            try:
                returned = con.execute(sql).fetchall()
            finally:
                con.execute("ROLLBACK")
            assert returned in ([("HELD",)], [(1,)]), (sql, returned)  # the column, never the function or literal
            for state, (grant, policy) in states.items():
                verdict = _decide(sql, engine, grant, schema, **policy)
                assert isinstance(verdict, Refusal), (sql, state, verdict)
        assert con.execute("SELECT count(*) FROM claim").fetchall() == [(0,)]
        grant, policy = states[f"{word} denied"]
        approved = _decide("INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING id", engine, grant, schema, **policy)
        assert isinstance(approved, ApprovedWrite), approved
        con.execute("BEGIN")
        try:
            assert con.execute(approved.target_sql).fetchall() == [(7,)]
        finally:
            con.execute("ROLLBACK")
    finally:
        con.close()


# A word in the source query keeps the source's own scope: the RETURNING reads the row written, and only its own words
# are read against the target. Each table has a column named like the word; with every column granted, both were
# approved on the base this change started from and run as below.
SOURCE_WORDS = [
    ("sqlite", "flags", "enabled", "true", "INSERT INTO flags (id, enabled) SELECT 7, TRUE RETURNING id"),
    ("duckdb", "events", "created_on", "current_date",
     "INSERT INTO events (id, created_on) SELECT 7, CURRENT_DATE RETURNING id"),
]


def _source_word_states(table, other, word):
    schema = {table: {"id", other, word}}
    return schema, {f"{word} ungranted": ({table: {"id", other}}, {}),
                    f"{word} denied": (schema, {"denied": {(table, word)}}),
                    f"{word} masked": (schema, {"masked": {(table, word)}}), "every column granted": (schema, {})}


@pytest.mark.parametrize("engine,table,other,word,sql", SOURCE_WORDS)
def test_a_word_in_the_source_of_an_insert_with_a_returning_keeps_the_source_s_reading(engine, table, other, word, sql):
    """Approved in every state; run natively, the row holds the literal's or the function's value, never the held
    column's, and the RETURNING answers id. An output alias named like the word declares a name and reads none."""
    schema, states = _source_word_states(table, other, word)
    for state, (grant, policy) in states.items():
        for statement in [sql, sql.replace("RETURNING id", f"RETURNING id AS {word}")]:
            verdict = _decide(statement, engine, grant, schema, **policy)
            assert isinstance(verdict, ApprovedWrite), (state, statement, verdict)
    grant, policy = states[f"{word} denied"]
    approved = _decide(sql, engine, grant, schema, **policy)
    kind = "date" if engine == "duckdb" else "integer"
    con = duckdb.connect() if engine == "duckdb" else sqlite3.connect(":memory:", isolation_level=None)
    try:
        con.execute(f'CREATE TABLE {table} (id integer PRIMARY KEY, {other} {kind}, "{word}" text DEFAULT \'HELD\')')
        expected = con.execute(f"SELECT {sql.split('SELECT 7, ')[1].split(' RETURNING')[0]}").fetchall()[0][0]
        assert con.execute(approved.target_sql).fetchall() == [(7,)]
        assert con.execute(f"SELECT * FROM {table}").fetchall() == [(7, expected, "HELD")]
    finally:
        con.close()


def test_a_word_the_parse_reads_as_a_column_in_a_returning_is_held_as_that_column():
    """SQLite has no localtimestamp keyword: the parse reads `RETURNING localtimestamp` as the target's column, and so
    does SQLite (measured on 3.50.4), so the grant and the policy hold it as any column, and the word rule, which a
    column the checks read accounts for, does not refuse it where every column may be read."""
    schema, states = _word_states("localtimestamp")
    sql = "INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING localtimestamp"
    for state, (grant, policy) in states.items():
        verdict = _decide(sql, "sqlite", grant, schema, **policy)
        if state == "every column granted":
            assert isinstance(verdict, ApprovedWrite), verdict
        else:
            assert isinstance(verdict, Refusal), (state, verdict)
            assert verdict.code is not RefusalCode.AMBIGUOUS_NILADIC_NAME, (state, verdict)


@pytest.mark.parametrize("engine,word", [("duckdb", "current_date"), ("sqlite", "true")])
def test_a_target_the_grant_does_not_hold_keeps_the_table_s_refusal_whatever_its_returning_says(engine, word):
    """A word of the RETURNING is read against the target only where the grant holds the target: else the refusal is
    the table check's, which says nothing of the table's columns."""
    schema = {"claim": {"id", word, "note"}, "sink": {"id", "note"}}
    verdict = _decide(f"INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING {word}", engine, {"sink": {"id", "note"}},
                      schema)
    assert isinstance(verdict, Refusal) and verdict.code is not RefusalCode.AMBIGUOUS_NILADIC_NAME, verdict
    assert word not in verdict.message, verdict


def test_through_the_duckdb_file_adapter_a_word_an_insert_returns_is_refused_and_one_in_its_source_runs(tmp_path):
    """Through the deployment adapter, a DuckDB file: a RETURNING of the word, with a source of constants, one reading a
    table and VALUES, is refused in every state and nothing is written; the same word in the source alone is approved
    and runs, returning id."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import SourceSpec

    path = str(tmp_path / "events.duckdb")
    con = duckdb.connect(path)
    con.execute('CREATE TABLE events (id integer PRIMARY KEY, created_on date, "current_date" text DEFAULT \'HELD\')')
    con.execute("CREATE TABLE sink (id integer, note text)")
    con.execute("INSERT INTO sink VALUES (8, 'n8')")
    con.close()
    adapter = adapter_for(SourceSpec(id="s", kind="duckdb", target=path, catalog="src", schema="main"), read_only=False)
    schema, states = _source_word_states("events", "created_on", "current_date")
    schema["sink"] = {"id", "note"}
    try:
        for state, (grant, policy) in states.items():
            grant = {**grant, "sink": {"id", "note"}}
            visible = {t: set(c) for t, c in grant.items()}

            def decided(sql):
                return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                                    policy=AccessPolicy(policy_schema=schema, **policy), adapter=adapter,
                                    dialect="duckdb", writes_enabled=True)

            for sql in ["INSERT INTO events (id, created_on) SELECT 7, CURRENT_DATE RETURNING current_date",
                        "INSERT INTO events (id, created_on) SELECT id, CURRENT_DATE FROM sink RETURNING current_date",
                        "INSERT INTO events (id, created_on) VALUES (7, CURRENT_DATE) RETURNING current_date"]:
                verdict = decided(sql)
                assert isinstance(verdict, Refusal), (state, sql, verdict)
                assert verdict.code is RefusalCode.AMBIGUOUS_NILADIC_NAME, (state, sql, verdict)
            approved = decided("INSERT INTO events (id, created_on) SELECT 7, CURRENT_DATE RETURNING id")
            assert isinstance(approved, ApprovedWrite), (state, approved)
            assert adapter.execute(approved.target_sql) == [(7,)]
            assert [row[2] for row in adapter.execute("SELECT * FROM events")] == ["HELD"]
            adapter.execute("DELETE FROM events WHERE id = 7")
        assert adapter.execute("SELECT * FROM events") == []
    finally:
        getattr(adapter, "close", lambda: None)()


# DuckDB writes a STRUCT's fields where BY NAME meets UNNEST of one, whatever the alias says (measured on 1.5.4).
STRUCTS = {"claim": {"id", "note", "width", "height"}, "src": {"id", "s"}}


@pytest.mark.parametrize("sql", [
    "INSERT INTO claim BY NAME SELECT id, UNNEST(s) AS note FROM src",
    "INSERT INTO claim BY NAME SELECT id, UNNEST(s) FROM src",
    "INSERT INTO claim BY NAME SELECT id, upper(UNNEST(s)) AS note FROM src",
])
def test_by_name_over_an_output_that_may_expand_writes_every_column(sql):
    from mnemiq.sql.scope import insert_columns

    assert insert_columns(parse_one(sql, read="duckdb")) is None
    withheld = {"claim": STRUCTS["claim"] - {"width"}, "src": STRUCTS["src"]}
    verdict = _decide(sql, "duckdb", withheld, STRUCTS)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.message.startswith("Unless an INSERT lists each column it writes"), verdict.message
    assert isinstance(_decide(sql, "duckdb", STRUCTS, STRUCTS), ApprovedWrite)


def test_on_duckdb_by_name_writes_a_struct_s_fields_where_unnest_meets_it():
    """What the rule above stands on."""
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INTEGER, note TEXT, width INTEGER, height INTEGER)")
    con.execute("CREATE TABLE src (id INTEGER, s STRUCT(width INTEGER, height INTEGER))")
    con.execute("INSERT INTO src VALUES (1, {'width': 5, 'height': 7})")
    con.execute("INSERT INTO claim BY NAME SELECT id, UNNEST(s) AS note FROM src")
    assert con.execute("SELECT * FROM claim").fetchall() == [(1, None, 5, 7)]


@pytest.mark.parametrize("sql,writes", [
    ("INSERT INTO sink BY NAME SELECT (SELECT unnest([7])) AS id", ["id"]),
    ("INSERT INTO sink BY NAME SELECT (SELECT max(x) FROM unnest([7, 8]) AS t(x)) AS id", ["id"]),
    ("INSERT INTO sink BY NAME SELECT unnest([7]) AS id", None),
])
def test_by_name_reads_an_unnest_inside_a_nested_query_as_that_query_s(sql, writes):
    """An UNNEST inside a scalar subquery expands the subquery's rows, not the outer projection: the output is named
    by its alias, and only an UNNEST of the projection itself makes it every column."""
    from mnemiq.sql.scope import insert_columns

    names = insert_columns(parse_one(sql, read="duckdb"))
    assert (None if names is None else [name.name for name in names]) == writes


def test_on_duckdb_by_name_with_an_unnest_in_a_scalar_subquery_writes_its_alias_alone():
    """Only id granted: approved, and run, the row holds 7 and the other column's default."""
    grant = {"sink": {"id"}}
    schema = {"sink": {"id", "note"}}
    verdict = _decide("INSERT INTO sink BY NAME SELECT (SELECT unnest([7])) AS id", "duckdb", grant, schema)
    assert isinstance(verdict, ApprovedWrite), verdict
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE sink (id INTEGER, note TEXT DEFAULT 'unused')")
        con.execute(verdict.target_sql)
        assert con.execute("SELECT * FROM sink").fetchall() == [(7, "unused")]
    finally:
        con.close()


# A wide table: each column an INSERT writes is read against the table's columns indexed once, one lookup each, not
# one pass over the grant each, so the readings of a decision grow with the table's width, not with its square.
WIDTH = 2048


def _wide(engine):
    """The wide table's name and columns as the engine's catalog lists them (on Oracle upper case)."""
    upper = engine == "oracle"
    return ("WIDE" if upper else "wide"), [f"C{i}" if upper else f"c{i}" for i in range(WIDTH)]


@pytest.mark.parametrize("dialect,name,quoted,stored,read", [
    ("postgres", "Ssn", False, ("ssn", "Ssn", "SSN"), ("ssn",)),
    ("postgres", "Ssn", True, ("ssn", "Ssn", "SSN"), ("Ssn",)),
    ("oracle", "ssn", False, ("ssn", "Ssn", "SSN"), ("SSN",)),
    ("duckdb", "SSN", True, ("ssn", "Ssn", "note"), ("ssn", "Ssn")),  # read alike: the engine's choice
    ("mysql", "Ssn", False, ("ssn", "Ssn"), ("Ssn",)),  # no rules here: as written
    ("oracle", "\u1fb3N", False, ("\u1fb3N",), ()),  # a fold not measured: no column, even of that spelling
    ("oracle", "\u1fb3N", True, ("\u1fb3N",), ("\u1fb3N",)),
])
def test_a_name_is_read_against_a_table_s_index_as_against_its_columns(dialect, name, quoted, stored, read):
    """The index of a table's columns (`identifiers.column_index`) answers each name as `columns_read` has, in the
    columns' order, which `columns_read` now reads through; and a stored name whose unquoted fold is not known is
    written quoted (`column_as_stored`)."""
    from mnemiq.sql.identifiers import column_as_stored, column_index, columns_read, columns_read_in

    assert columns_read_in(name, quoted=quoted, index=column_index(stored, dialect), dialect=dialect) == read
    assert columns_read(name, quoted=quoted, stored=stored, dialect=dialect) == read
    if not read and not quoted:
        assert column_as_stored(name, dialect).args.get("quoted"), column_as_stored(name, dialect)


@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
def test_an_insert_over_a_wide_table_is_decided_in_time_linear_in_its_width(engine, monkeypatch):
    """Every column granted: an INSERT writing every column, the same with a source listing the table's columns, a DuckDB
    BY NAME source writing every column, and an INSERT listing all 2,048, each approved, each reading each column's name
    a bounded number of times (the identifier reading counted), and those writing every column decided well under a
    second. Then one column left out of the grant, or held by the source alone, refuses the INSERT writing every
    column, as before."""
    import gc
    import time

    import mnemiq.sql.identifiers as identifiers

    table, cols = _wide(engine)
    grant = {table: set(cols)}
    statements = [(f"INSERT INTO {table} VALUES (1)", None, True),
                  (f"INSERT INTO {table} VALUES (1)", _Inventory({table: cols}), True),
                  (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(str(i) for i in range(WIDTH))})", None,
                   False)]
    if engine == "duckdb":
        statements.append(("INSERT INTO wide BY NAME (SELECT 1 AS c0 UNION ALL BY NAME SELECT 2 AS c0)", None, True))
    real, reads = identifiers.resolve, [0]

    def counted(*args, **kwargs):
        reads[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(identifiers, "resolve", counted)

    def decided(sql, granted, source=None, schema=grant):
        visible = {t: set(c) for t, c in granted.items()}
        return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                            policy=AccessPolicy(policy_schema=schema), adapter=source, dialect=engine, target=engine,
                            writes_enabled=True)

    for sql, source, timed in statements:
        reads[0] = 0
        gc.disable()  # a collection walks every object the whole run holds, for as long as the limit: not this decision's time
        try:
            start = time.perf_counter()
            verdict = decided(sql, grant, source)
            took = time.perf_counter() - start
        finally:
            gc.enable()
        assert isinstance(verdict, ApprovedWrite), (sql[:60], verdict)
        assert reads[0] < 16 * WIDTH, (sql[:60], reads[0])
        if timed:
            assert took < 1.0, (sql[:60], took)
    every = f"INSERT INTO {table} VALUES (1)"
    assert isinstance(decided(every, {table: set(cols[:-1])}, schema={table: set(cols)}), Refusal)
    added = "ZZ_ADDED" if engine == "oracle" else "zz_added"
    assert isinstance(decided(every, grant, _Inventory({table: [*cols, added]})), Refusal)


def _counting(monkeypatch, module, name, counts):
    """`module.name` replaced by a wrapper counting its calls in `counts[name]`; nothing where the module has none."""
    real = getattr(module, name, None)
    if real is None:
        return

    def counted(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)


@pytest.mark.parametrize("engine", ["duckdb", "postgres", "oracle"])
def test_a_read_of_many_columns_of_a_wide_table_scans_for_each_and_indexes_none(engine, monkeypatch):
    """A SELECT of 64 columns of a 2,048-column table: each name a reading of the table's columns, as a single lookup
    is, and no index of the table built for it, so a read costs what it did before any index existed. An INSERT whose
    RETURNING names 64 of them reads the table's columns once per decision, the RETURNING's names then one lookup each."""
    import mnemiq.sql.authz_guard as authz_guard
    import mnemiq.sql.identifiers as identifiers
    import mnemiq.sql.scope as scope
    from mnemiq.sql.decide import decide

    table, cols = _wide(engine)
    schema = {table: set(cols)}
    counts: dict[str, int] = {}
    _counting(monkeypatch, identifiers, "resolve", counts)
    for module in (identifiers, scope, authz_guard):
        _counting(monkeypatch, module, "column_index", counts)
    verdict = decide(f"SELECT {', '.join(cols[:64])} FROM {table} WHERE {cols[0]} = 1", {table: set(cols)},
                     dialect=engine, target=engine, policy=AccessPolicy(policy_schema=schema))
    assert getattr(verdict, "code", None) is None, verdict
    assert counts.get("column_index", 0) == 0, counts
    assert counts["resolve"] < 10 * 64 * WIDTH, counts  # each name read against the table, a few times per decision
    if engine == "oracle":
        return  # Oracle takes no RETURNING after a SELECT
    counts.clear()
    verdict = _decide(f"INSERT INTO {table} ({cols[0]}) SELECT 1 RETURNING {', '.join(cols[:64])}", engine, schema,
                      schema)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert counts["resolve"] < 16 * WIDTH, counts


def test_an_insert_listing_many_columns_beside_a_wide_policy_reads_the_policy_once_per_check(monkeypatch):
    """1,024 columns listed and 1,024 others denied: approved, the policy folded for the target once per check, not
    once per written name."""
    import mnemiq.sql.policy as policy_module

    cols = [f"c{i}" for i in range(WIDTH)]
    listed, denied = cols[:1024], cols[1024:]
    counts: dict[str, int] = {}
    _counting(monkeypatch, policy_module, "names_one_object", counts)
    verdict = _decide(f"INSERT INTO wide ({', '.join(listed)}) VALUES ({', '.join('1' for _ in listed)})", "duckdb",
                      {"wide": set(cols)}, {"wide": set(cols)}, denied={("wide", c) for c in denied})
    assert isinstance(verdict, ApprovedWrite), verdict
    assert counts["names_one_object"] < 16 * len(denied), counts
    held = _decide("INSERT INTO wide (c0, c2047) VALUES (1, 1)", "duckdb", {"wide": set(cols)}, {"wide": set(cols)},
                   denied={("wide", c) for c in denied})
    assert isinstance(held, Refusal) and held.code is RefusalCode.UNAUTHORIZED_COLUMN, held


class _ByTable(_Inventory):
    """A stand-in source that reads one table's columns on its own (`table_columns`), as the deployment adapters do,
    and whose whole inventory must not be read; counts the tables asked about."""

    def __init__(self, columns=None, fault=None):
        super().__init__(columns, fault)
        self.names: list[str] = []

    def table_columns(self, name):
        self.names.append(name)
        if self.fault is not None:
            raise self.fault
        return [(t, c, "text") for t, cs in self.columns.items() if t.lower() == name.lower() for c in cs]

    def list_columns(self):
        raise AssertionError("the whole inventory was read for one table's columns")


@pytest.mark.parametrize("source,code", [
    (_ByTable({"claim": ["id", "note", "ssn"]}), RefusalCode.UNKNOWN_COLUMN),  # a column the grant leaves out
    (_ByTable({"claim": ["id", "note"]}), None),
    (_ByTable({"sink": ["id", "note"]}), RefusalCode.UNKNOWN_COLUMN),  # lists none of the table
    (_ByTable(fault=PermissionError("permission denied for schema")), RefusalCode.UNKNOWN_COLUMN),
    (_ByTable(fault=ConnectionError("down")), RefusalCode.SOURCE_UNAVAILABLE),
], ids=["gained a column", "as the snapshot", "lists none of the table", "refuses the question", "does not answer"])
def test_a_source_reading_one_table_s_columns_is_asked_for_that_table_alone(source, code):
    """Where the source reads one table's columns on its own, an INSERT writing every column asks it for the table's
    name, once, and never for its whole inventory; every answer is read as the whole inventory's would be."""
    verdict = _decide_on("INSERT INTO claim VALUES (9, 'n9')", source)
    if code is None:
        assert isinstance(verdict, ApprovedWrite), verdict
    else:
        assert isinstance(verdict, Refusal) and verdict.code is code, verdict
    assert source.names == ["claim"], source.names


def test_on_postgresql_a_case_twin_from_a_table_scoped_read_is_no_stand_in():
    """The source answers for `Claim` as well when asked about claim, without regard to case: the exact match is the
    engine's, so a table created as "Claim" says nothing of claim."""
    grant = {"claim": {"id", "note"}}
    source = _ByTable({"Claim": ["id", "note"]})
    verdict = decide_write("INSERT INTO claim VALUES (9, 'n9')", grant, GrantSet(frozenset(grant),
                           writable=frozenset(grant)), policy=AccessPolicy(policy_schema=grant), adapter=source,
                           dialect="postgres", writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
    assert verdict.message.startswith("Which columns 'claim' holds now could not be read"), verdict.message


def test_the_table_scoped_wrapper_reads_one_table_from_a_source_that_cannot_by_its_whole_inventory():
    """Over a source with no read of its own for one table, the wrapper keeps the inventory's rows of that table,
    bare or after a catalog (`catalog.table`), and leaves the exact match to the caller."""
    from mnemiq.adapters.scoped import TableScopedAdapter

    inner = _Inventory({"claim": ["id", "note"], "a.CLAIM": ["id"], "claims": ["x"], "b.other": ["y"]})
    wrapper = TableScopedAdapter(inner, ("other",), "s")
    assert sorted(wrapper.table_columns("Claim")) == [("a.CLAIM", "id", "text"), ("claim", "id", "text"),
                                                      ("claim", "note", "text")]


def test_the_policy_folds_a_table_s_denied_and_masked_columns_as_it_answers_for_each():
    """`held_columns` holds exactly the columns `denies` or `masks` answers for, the table's spelling folded as they
    fold it."""
    policy = AccessPolicy(denied={("claim", "SSN"), ("other", "note")}, masked={("CLAIM", "dob")})
    held = policy.held_columns("Claim")
    assert held == {"ssn", "dob"}
    for column in ["ssn", "SSN", "Dob", "note", "id"]:
        assert (column.lower() in held) == (policy.denies("Claim", column) or policy.masks("Claim", column))


@pytest.mark.parametrize("dialect,stored,names", [
    ("postgres", {"ssn", "Ssn", "note"}, ["ssn", '"Ssn"', "SSN", '"SSN"', "zzz"]),
    ("oracle", {"SSN", "Ssn", "\u1fb3N", "NOTE"}, ["ssn", '"Ssn"', "\u1fb3N", '"\u1fb3N"', "\u24d0N"]),
    ("duckdb", {"ssn", "Ssn", "note"}, ["ssn", '"SSN"', "zzz"]),
    ("mysql", {"ssn", "Ssn"}, ["ssn", "SSN"]),
])
def test_a_table_binds_a_name_through_its_index_as_through_its_columns(dialect, stored, names):
    """`scope._schema_lists` answers alike with the table's `column_index` and without it, a name whose unquoted fold
    is not known included: the binding of a write's own clauses reads each table through its index."""
    from mnemiq.sql.identifiers import column_index
    from mnemiq.sql.scope import _schema_lists

    columns = {"t": stored}
    for spelled in names:
        column = parse_one(f"SELECT {spelled} FROM t", read=dialect).selects[0]
        assert (_schema_lists(columns, "t", column, dialect, column_index(stored, dialect))
                == _schema_lists(columns, "t", column, dialect)), spelled


def test_each_duckdb_adapter_reads_one_table_s_columns_as_its_whole_inventory_holds_them(tmp_path):
    """A DuckDB file, SQLite through DuckDB, a federation of two SQLite files and the table-scoped wrapper (a table out
    of its scope included: execution is not narrowed): `table_columns` of a name, in any case, are the rows
    `list_columns` (or the execution source's inventory) holds for that name."""
    from mnemiq.adapters.federated import FederatedAdapter
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.adapters.scoped import TableScopedAdapter
    from mnemiq.config import SourceSpec

    ddl = ["CREATE TABLE claim (id integer, note text, ssn text)", "CREATE TABLE claims (id integer)",
           "CREATE TABLE other (x integer, y text)"]
    paths = {}
    for kind in ("duckdb", "sqlite", "sqlite2"):
        paths[kind] = str(tmp_path / f"{kind}.db")
        con = duckdb.connect(paths[kind]) if kind == "duckdb" else sqlite3.connect(paths[kind])
        for statement in ddl:
            con.execute(statement)
        if kind != "duckdb":
            con.commit()
        con.close()
    adapters = [adapter_for(SourceSpec(id="d", kind="duckdb", target=paths["duckdb"], catalog="src", schema="main")),
                adapter_for(SourceSpec(id="s", kind="sqlite", target=paths["sqlite"], catalog="src", schema="main")),
                FederatedAdapter([SourceSpec(id="a", kind="sqlite", target=paths["sqlite"], catalog="a", schema="main"),
                                  SourceSpec(id="b", kind="sqlite", target=paths["sqlite2"], catalog="b",
                                             schema="main")])]
    adapters.append(TableScopedAdapter(adapters[0], ("other",), "d"))
    try:
        for adapter in adapters:
            whole = (adapter.execution_columns() if hasattr(adapter, "execution_columns") else adapter.list_columns())
            for name in ("claim", "CLAIM", "Claims", "missing"):
                expected = sorted(row for row in whole if str(row[0]).rsplit(".", 1)[-1].lower() == name.lower())
                assert sorted(adapter.table_columns(name)) == expected, (type(adapter).__name__, name)
            assert any(row[1] == "ssn" for row in adapter.table_columns("claim")), type(adapter).__name__
    finally:
        for adapter in adapters:
            getattr(adapter, "close", lambda: None)()


def test_with_no_source_the_snapshot_alone_decides_as_before():
    assert isinstance(_decide_on("INSERT INTO claim VALUES (9, 'n9')", None), ApprovedWrite)


def test_a_table_the_grant_does_not_hold_asks_the_source_nothing():
    source = _Inventory({"claim": ["id", "note", "ssn"]})
    verdict = _decide_on("INSERT INTO claim SELECT id, note FROM sink", source, grant={"sink": {"id", "note"}})
    assert isinstance(verdict, Refusal) and "ssn" not in verdict.message, verdict
    assert source.asked == 0


# --- what the refusal may say ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("sql", [
    "INSERT INTO claim (id, ssn) VALUES (9, 'w')",
    "INSERT INTO claim VALUES (9, 'w', 'n')",
])
@pytest.mark.parametrize("policy", [{"denied": {("claim", "ssn")}}, {"masked": {("claim", "ssn")}}])
def test_a_table_the_grant_does_not_hold_is_refused_saying_nothing_of_its_columns(sql, policy):
    """The policy denies or masks a column of a table the caller is granted nothing of: the refusal is the one an INSERT
    naming none of its held columns gets, under no policy, and names no column."""

    def decided(text, **kind):
        visible = {"sink": {"id", "note"}}
        return decide_write(text, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                            policy=AccessPolicy(policy_schema=SCHEMA, **kind), dialect="postgres",
                            writes_enabled=True)

    verdict, plain = decided(sql, **policy), decided("INSERT INTO claim (id, note) VALUES (9, 'w')")
    assert isinstance(verdict, Refusal) and isinstance(plain, Refusal), (verdict, plain)
    assert (verdict.code, verdict.message, verdict.subject) == (plain.code, plain.message, plain.subject)
    assert verdict.code in (RefusalCode.UNAUTHORIZED_TABLE, RefusalCode.UNAUTHORIZED_WRITE), verdict
    assert "ssn" not in verdict.message, verdict.message


# (engine, the target as listed, a source the engine reads as listed, statements naming the target unquoted)
MISREAD = [
    ("postgres", "EVENTS", "src", ["INSERT INTO EVENTS (ID, NOTE) SELECT id, note FROM src",
                                   "INSERT INTO EVENTS SELECT id, note FROM src",
                                   "INSERT INTO EVENTS (ID, NOTE) VALUES (1, 'x')"]),
    ("oracle", "events", "SRC", ["INSERT INTO events (id, note) SELECT ID, NOTE FROM SRC",
                                 "INSERT INTO events SELECT ID, NOTE FROM SRC",
                                 "INSERT INTO events (id, note) VALUES (1, 'x')"]),
]


@pytest.mark.parametrize("held", ["denied", "hidden"])
@pytest.mark.parametrize("engine,table,source,insert", [(e, t, s, i) for e, t, s, inserts in MISREAD
                                                         for i in inserts])
def test_a_target_the_engine_reads_as_another_table_keeps_the_table_s_refusal(engine, table, source, insert, held):
    """Listed as stored where the engine reads the unquoted name as another (PostgreSQL folds EVENTS to events, Oracle
    events to EVENTS): the INSERT is refused for its table, in the words the same INSERT naming no column the caller
    may not write gets, before any column it names is read."""
    column = "NOTE" if table.isupper() else "note"
    every = {table: {"ID", "NOTE"} if table.isupper() else {"id", "note"},
             source: {"ID", "NOTE"} if source.isupper() else {"id", "note"}}
    grant = dict(every) if held == "denied" else {**every, table: every[table] - {column}}
    policy = {"denied": {(table, column)}} if held == "denied" else {}

    def decided(sql, visible, **kind):
        return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                            policy=AccessPolicy(policy_schema=every, **kind), dialect=engine, writes_enabled=True)

    verdict, plain = decided(insert, grant, **policy), decided(insert, every)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_TABLE, verdict
    _same_refusal(verdict, plain)


# --- the reading of an INSERT's columns ------------------------------------------------------------------------------

@pytest.mark.parametrize("engine,sql,names", [
    ("postgres", "INSERT INTO claim (id, ssn) VALUES (1, 2)", ["id", "ssn"]),
    ("postgres", 'INSERT INTO claim AS c (id, "Ssn") VALUES (1, 2)', ["id", "Ssn"]),
    ("postgres", "INSERT INTO claim VALUES (1, 2)", None),
    ("postgres", "INSERT INTO claim SELECT 1, 2", None),
    ("postgres", "INSERT INTO claim DEFAULT VALUES", []),
    ("duckdb", "INSERT INTO claim (id, ssn) DEFAULT VALUES", ["id", "ssn"]),
    ("duckdb", "INSERT INTO claim BY NAME SELECT 1 AS id, x.ssn FROM x", ["id", "ssn"]),
    ("duckdb", "INSERT INTO claim BY NAME (SELECT 1 AS id)", ["id"]),
    ("duckdb", "INSERT INTO claim (id) BY NAME SELECT 1 AS id, 2 AS ssn", ["id", "id", "ssn"]),
    ("duckdb", "INSERT INTO claim BY NAME SELECT 1 AS id, 2", None),
    ("duckdb", "INSERT INTO claim BY NAME SELECT 1 AS id UNION ALL SELECT 2", ["id"]),
    ("duckdb", "INSERT INTO claim BY NAME (SELECT 1 AS id UNION ALL SELECT 2 AS ssn) UNION ALL SELECT 3", ["id"]),
    ("duckdb", "INSERT INTO claim BY NAME SELECT 1 AS id UNION ALL BY NAME SELECT 2 AS id", None),
    ("duckdb", "INSERT INTO claim BY NAME VALUES (1)", None),
    ("mysql", "INSERT INTO claim SET id = 1, ssn = 2", ["id", "ssn"]),
    ("postgres", "UPDATE claim SET ssn = 1 WHERE id = 2", []),
])
def test_the_columns_an_insert_writes_are_its_list_or_its_named_outputs(engine, sql, names):
    from mnemiq.sql.scope import insert_columns

    read = insert_columns(parse_one(sql, read=engine))
    assert (None if read is None else [name.name for name in read]) == names


def test_a_list_item_that_is_no_name_reads_as_every_column():
    from sqlglot import exp

    from mnemiq.sql.scope import insert_columns

    tree = parse_one("INSERT INTO claim (id, ssn) VALUES (1, 2)", read="postgres")
    tree.this.expressions[1].replace(exp.Literal.string("ssn"))
    assert insert_columns(tree) is None


# --- live: each engine writes only what the decider approved ---------------------------------------------------------

# (statement, whether it names ssn or writes every column), `{t}` the table, which holds id, ssn and note.
LIVE = {
    "common": [
        ("INSERT INTO {t} (id, ssn) VALUES (9, 'w')", True),
        ("INSERT INTO {t} (id, ssn) SELECT id + 10, note FROM {t}", True),
        ("INSERT INTO {t} (id, SSN) VALUES (9, 'w')", True),
        ("INSERT INTO {t} VALUES (9, 'w', 'n')", True),
        ("INSERT INTO {t} SELECT id + 10, note, note FROM {t}", True),
        ("INSERT INTO {t} (id, note) VALUES (9, 'w')", False),
        ("INSERT INTO {t} (note, id) SELECT note, id + 10 FROM {t}", False),
    ],
    "upsert": [
        ("INSERT INTO {t} (id, ssn) VALUES (1, 'w') ON CONFLICT (id) DO NOTHING", True),
        ("INSERT INTO {t} (id, ssn) VALUES (1, 'w') ON CONFLICT (id) DO UPDATE SET note = excluded.ssn", True),
        ("INSERT INTO {t} (id, note) VALUES (1, 'w') ON CONFLICT (id) DO UPDATE SET ssn = excluded.note", True),
        ("INSERT INTO {t} (id, note) VALUES (1, 'w') ON CONFLICT (id) DO UPDATE SET note = excluded.note", False),
    ],
    # A source of constants reads no table: the RETURNING is the target's all the same (a conflict target over ssn,
    # which needs ssn unique, is run on the table of twins below). DuckDB's PostgreSQL scanner takes no RETURNING.
    "returning": [
        ("INSERT INTO {t} (id, note) SELECT 9, 'w' RETURNING ssn", True),
        ("INSERT INTO {t} (id, note) SELECT 9, 'w' RETURNING id", False),
    ],
    "or": [
        ("INSERT OR REPLACE INTO {t} (id, ssn) VALUES (1, 'w')", True),
        ("INSERT OR IGNORE INTO {t} (id, ssn) VALUES (9, 'w')", True),
        ("INSERT OR IGNORE INTO {t} (id, note) VALUES (9, 'w')", False),
    ],
    "by name": [
        ("INSERT INTO {t} BY NAME SELECT 9 AS id, 'w' AS ssn", True),
        ("INSERT INTO {t} BY NAME SELECT 9 AS id, 'w' AS note", False),
    ],
    # A set operation's ORDER BY and LIMIT are its source's, not the INSERT's own clauses: `k` is its output column.
    "union": [
        ("INSERT INTO {t} (id, note) SELECT id + 10 AS k, note AS v FROM {t} UNION ALL SELECT id + 20, note FROM {t} "
         "ORDER BY k LIMIT 1", False),
        ("INSERT INTO {t} (id, ssn) SELECT id + 10 AS k, note AS v FROM {t} UNION ALL SELECT id + 20, note FROM {t} "
         "ORDER BY k LIMIT 1", True),
    ],
}
LIVE_ENGINES = {
    "postgres": ("postgres", ["common", "upsert", "returning", "union"]),
    "duckdb": ("duckdb", ["common", "upsert", "returning", "or", "by name", "union"]),
    "duckdb over postgres": ("duckdb", ["common", "upsert", "or", "by name", "union"]),
    "sqlite": ("sqlite", ["common", "upsert", "returning", "or", "union"]),
    "oracle": ("oracle", ["common"]),
}


class _Live:
    """A table `t` (id, ssn, note) holding two rows, on one engine, and on PostgreSQL and Oracle a table `w` holding
    id, "Ssn", ssn (unique) and note as well; `after` runs a statement in a transaction it rolls back and answers
    every row of both, or the error."""

    def __init__(self, name: str) -> None:
        self.name = name
        run = uuid.uuid4().hex[:10]
        self.schema = f"m_insert_{run}"
        self.t, self.w = ("T", "W") if name == "oracle" else ("t", "w")
        twin = name in ("postgres", "oracle")
        if name == "oracle":
            oracledb = pytest.importorskip("oracledb")
            self.con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                                        password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"),
                                        dsn=ORACLE_DSN)
            self.t, self.w = f"MQ_INS_{run.upper()}_T", f"MQ_INS_{run.upper()}_W"
            text = "VARCHAR2(40)"
        elif name in ("postgres", "duckdb over postgres"):
            import psycopg

            self.dsn = server_dsn()
            self.pg = psycopg.connect(self.dsn, autocommit=True)
            self.pg.execute(f"CREATE SCHEMA {self.schema}")
            self.pg.execute(f"SET search_path TO {self.schema}")
            text = "text"
        else:
            text = "text"
        ddl = [f"CREATE TABLE {self.t} (id integer PRIMARY KEY, ssn {text}, note {text})",
               f"INSERT INTO {self.t} (id, ssn, note) VALUES (1, 's1', 'n1')",
               f"INSERT INTO {self.t} (id, ssn, note) VALUES (2, 's2', 'n2')"]
        if twin:
            ddl += [f'CREATE TABLE {self.w} (id integer PRIMARY KEY, "Ssn" {text}, ssn {text} UNIQUE, note {text})',
                    f'INSERT INTO {self.w} (id, "Ssn", ssn, note) VALUES (1, \'S1\', \'s1\', \'n1\')']
        self.tables = [self.t, self.w] if twin else [self.t]
        if name == "oracle":
            cursor = self.con.cursor()
            for statement in ddl:
                cursor.execute(statement.replace("integer", "NUMBER"))
            self.con.commit()
        elif name in ("postgres", "duckdb over postgres"):
            for statement in ddl:
                self.pg.execute(statement)
            if name == "duckdb over postgres":
                from mnemiq.duckdb_extensions import load_extension

                self.con = duckdb.connect()
                load_extension(self.con, "postgres", local_only=False)
                self.con.execute("ATTACH '{}' AS source (TYPE postgres)".format(self.dsn.replace("'", "''")))
                self.con.execute(f"USE source.{self.schema}")
        elif name == "duckdb":
            self.con = duckdb.connect()
            for statement in ddl:
                self.con.execute(statement)
        else:
            self.con = sqlite3.connect(":memory:", isolation_level=None)
            for statement in ddl:
                self.con.execute(statement)

    def _rows(self, run):
        return [sorted(run(f"SELECT * FROM {table}"), key=repr) for table in self.tables]

    def after(self, sql: str | None):
        """Every row of each table after `sql` (None: as they are), rolled back; or the error's type."""
        if self.name == "oracle":
            cursor = self.con.cursor()

            def run(q):
                cursor.execute(q)
                return cursor.fetchall() if cursor.description else []
            try:
                if sql is not None:
                    run(sql)
                return self._rows(run)
            except Exception as exc:  # noqa: BLE001 -- compared like the rows
                return type(exc).__name__
            finally:
                self.con.rollback()
        con = self.pg if self.name == "postgres" else self.con
        con.execute("BEGIN")
        try:
            if sql is not None:
                con.execute(sql)
            return self._rows(lambda q: con.execute(q).fetchall())
        except Exception as exc:  # noqa: BLE001 -- compared like the rows
            return type(exc).__name__
        finally:
            con.execute("ROLLBACK")

    def close(self):
        if self.name == "oracle":
            cursor = self.con.cursor()
            for table in self.tables:
                cursor.execute(f"DROP TABLE {table} PURGE")
            self.con.close()
            return
        if self.name in ("duckdb", "sqlite", "duckdb over postgres"):
            self.con.close()
        if self.name in ("postgres", "duckdb over postgres"):
            self.pg.execute(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE")
            self.pg.close()


def _live_params():
    for name in LIVE_ENGINES:
        marks = []
        if name == "oracle":
            marks = [pytest.mark.integration,
                     pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")]
        yield pytest.param(name, marks=marks, id=name)


@pytest.fixture(scope="module", params=list(_live_params()))
def live(request):
    made = _Live(request.param)
    yield made
    made.close()


def _held(live, kind):
    """The grant and the policy of state `kind` over the live tables, spelled as the engine's catalog lists them."""
    upper = live.name == "oracle"
    t, ssn, columns = live.t, "SSN" if upper else "ssn", {"ID", "SSN", "NOTE"} if upper else {"id", "ssn", "note"}
    schema = {t: set(columns)}
    if kind == "ssn ungranted":
        return {t: columns - {ssn}}, schema, {}
    if kind == "every column granted":
        return schema, schema, {}
    return schema, schema, {"denied" if kind == "ssn denied" else "masked": {(t, ssn)}}


def _written(live, sql, grant, schema, policy):
    """The decider's verdict on `sql` and the rows the table holds after it: what its approved text writes, rolled
    back; nothing is sent for a refused one."""
    engine = LIVE_ENGINES[live.name][0]
    visible = {t: set(c) for t, c in grant.items()}
    verdict = decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                           policy=AccessPolicy(policy_schema=schema, **policy), dialect=engine, writes_enabled=True)
    return verdict, live.after(None if isinstance(verdict, Refusal) else verdict.target_sql)


@pytest.mark.parametrize("kind", [*HELD, "every column granted"])
def test_each_engine_writes_only_the_columns_the_decider_holds_writable(live, kind):
    """In a state that holds ssn, each statement naming ssn or writing every column is refused, and its table is as it
    was; every other statement, and each of them where every column may be written, is approved and leaves the table
    as the statement as asked leaves it."""
    grant, schema, policy = _held(live, kind)
    before = live.after(None)
    statements = [s for group in LIVE_ENGINES[live.name][1] for s in LIVE[group]]
    wrong, wrote = [], 0
    for template, names_ssn in statements:
        sql = template.format(t=live.t)
        verdict, rows = _written(live, sql, grant, schema, policy)
        if names_ssn and kind != "every column granted":
            if not isinstance(verdict, Refusal) or rows != before:
                wrong.append(("approved", sql, verdict, rows))
            continue
        asked = live.after(sql)
        if isinstance(verdict, Refusal) or rows != asked or isinstance(asked, str):
            wrong.append(("refused or written otherwise", sql, verdict, rows, asked))
        wrote += rows != before
    assert not wrong, wrong
    assert wrote >= 2, "too few approved statements changed the table for the comparison to say anything"


# Each statement and the columns of `w` it names: "folded", the one an unquoted Ssn is (ssn on PostgreSQL, SSN on
# Oracle), and "Ssn", the one a quoted "Ssn" is.
TWIN_LIVE = [
    ("INSERT INTO {w} (id, Ssn) VALUES (9, 'x')", {"folded"}),
    ('INSERT INTO {w} (id, "Ssn") VALUES (9, \'x\')', {"Ssn"}),
    ('INSERT INTO {w} (id, "Ssn") SELECT id + 10, note FROM {w}', {"Ssn"}),
    ("INSERT INTO {w} (id, Ssn) SELECT id + 10, note FROM {w}", {"folded"}),
    ('INSERT INTO {w} (id, "Ssn") VALUES (9, \'x\') ON CONFLICT (ssn) DO NOTHING', {"Ssn", "folded"}),
    ("INSERT INTO {w} (id, Ssn) VALUES (9, 's1') ON CONFLICT (ssn) DO NOTHING", {"folded"}),  # meets row 1's ssn
    ("INSERT INTO {w} (id, note) SELECT 9, 'x' ON CONFLICT (ssn) DO NOTHING", {"folded"}),  # a source of constants
]


@pytest.mark.parametrize("left_out", ["folded", "Ssn"])
def test_each_spelling_writes_the_column_the_engine_reads_it_as_only_where_that_one_is_granted(live, left_out):
    if live.name not in ("postgres", "oracle"):
        pytest.skip("a case twin is a column of an engine that keeps a quoted name's case")
    upper = live.name == "oracle"
    every = {"ID", "Ssn", "SSN", "NOTE"} if upper else {"id", "Ssn", "ssn", "note"}
    hidden = ("SSN" if upper else "ssn") if left_out == "folded" else "Ssn"
    grant, schema = {live.w: every - {hidden}}, {live.w: every}
    wrong = []
    for template, names in TWIN_LIVE:
        sql = template.format(w=live.w)
        if upper and "ON CONFLICT" in sql:
            continue  # no upsert of this spelling on Oracle
        verdict, rows = _written(live, sql, grant, schema, {})
        if left_out not in names:
            asked = live.after(sql)
            if isinstance(verdict, Refusal) or rows != asked or isinstance(asked, str):
                wrong.append(("refused or written otherwise", sql, verdict, rows, asked))
        elif not isinstance(verdict, Refusal) or rows != live.after(None):
            wrong.append(("approved", sql, verdict, rows))
    assert not wrong, wrong


def test_on_postgresql_an_unquoted_name_writes_its_folded_twin():
    """What the refusal of `INSERT ... (id, Ssn)` beside a granted "Ssn" stands on: PostgreSQL writes ssn."""
    made = _Live("postgres")
    try:
        rows = made.after(f"INSERT INTO {made.w} (id, Ssn, note) VALUES (9, 'x', 'n')")
        assert (9, None, "x", "n") in rows[1], rows
    finally:
        made.close()


# --- live: a column added at the source after the snapshot ---------------------------------------------------------

class _PgSource:
    """PostgreSQL 16 read directly, the statement decided as PostgreSQL reads it: its catalogue says what each table
    of the public schema holds, and psycopg runs what is approved."""

    dialect = "postgres"

    def __init__(self, dsn):
        import psycopg

        self.con = psycopg.connect(dsn, autocommit=True)

    def list_columns(self):
        return self.con.execute("SELECT table_name, column_name, data_type FROM information_schema.columns "
                                "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position").fetchall()

    def execute(self, sql, timeout_s=None):
        cursor = self.con.execute(sql)
        return cursor.fetchall() if cursor.description else []

    def close(self):
        self.con.close()


ADDED = ["postgres", "duckdb over postgres", "duckdb", "sqlite through duckdb",
         pytest.param("oracle", marks=[pytest.mark.integration, pytest.mark.skipif(
             not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")])]


@pytest.fixture(params=ADDED)
def added(request, tmp_path):
    """A table holding id and note when the snapshot was read, which has since gained ssn, on one engine as a
    deployment writes to it: the source's adapter, the dialect the decider reads it in, the table's name and a reader
    of its rows (id, note, ssn)."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import SourceSpec

    name, run = request.param, uuid.uuid4().hex[:10]
    ddl = ["CREATE TABLE {t} (id integer PRIMARY KEY, note {text})", "INSERT INTO {t} (id, note) VALUES (1, 'n1')",
           "ALTER TABLE {t} ADD {column} ssn {text}"]
    cleanup = []
    if name == "oracle":
        oracledb = pytest.importorskip("oracledb")
        from mnemiq.adapters.oracle import OracleAdapter

        con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                               password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
        table = f"MQ_ADD_{run.upper()}"
        cursor = con.cursor()
        for statement in ddl:
            cursor.execute(statement.format(t=table, text="VARCHAR2(40)", column="").replace("integer", "NUMBER")
                           .replace("ADD  ssn VARCHAR2(40)", "ADD (ssn VARCHAR2(40))"))
        con.commit()
        user = con.cursor().execute("SELECT USER FROM dual").fetchone()[0]
        adapter, dialect = OracleAdapter.over(con, oracledb, schema=user, read_only=False), "oracle"
        cleanup.append(lambda: (con.cursor().execute(f"DROP TABLE {table} PURGE"), con.close()))
    elif name in ("postgres", "duckdb over postgres"):
        import psycopg
        from psycopg import sql as pgsql
        from psycopg.conninfo import make_conninfo

        server, database, table = server_dsn(), f"m_added_{run}", "claim"
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(database)))
        dsn = make_conninfo(server, dbname=database)
        with psycopg.connect(dsn, autocommit=True) as con:
            for statement in ddl:
                con.execute(statement.format(t=table, text="text", column="COLUMN"))
        if name == "postgres":
            adapter, dialect = _PgSource(dsn), "postgres"
        else:
            adapter = adapter_for(SourceSpec(id="s", kind="postgres", target=dsn, catalog="src", schema="public"),
                                  read_only=False)
            dialect = "duckdb"

        def drop():
            getattr(adapter, "close", lambda: None)()
            with psycopg.connect(server, autocommit=True) as admin:
                admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(database)))
        cleanup.append(drop)
    else:
        kind, table = ("duckdb" if name == "duckdb" else "sqlite"), "claim"
        path = str(tmp_path / f"added.{kind}")
        con = duckdb.connect(path) if kind == "duckdb" else sqlite3.connect(path)
        for statement in ddl:
            con.execute(statement.format(t=table, text="text", column="COLUMN"))
        con.commit() if kind == "sqlite" else None
        con.close()
        adapter = adapter_for(SourceSpec(id="s", kind=kind, target=path, catalog="src", schema="main"), read_only=False)
        dialect = "duckdb"
        cleanup.append(lambda: getattr(adapter, "close", lambda: None)())

    def rows():
        return sorted(tuple(r) for r in adapter.execute(f"SELECT id, note, ssn FROM {table} ORDER BY id"))

    yield name, adapter, dialect, table, rows
    for step in cleanup:
        step()


def test_an_insert_writing_every_column_is_refused_where_the_source_holds_one_the_snapshot_does_not(added):
    """Decided with the source's adapter, as `Runtime.write` decides: the snapshot (the grant and the policy's schema)
    lists the table's id and note, the source's table has gained ssn. An INSERT that does not list its columns is
    refused and the table is as it was; one listing the snapshot's columns is approved and writes them; with the
    snapshot listing ssn too, the INSERT that does not list its columns is approved and writes it."""
    name, adapter, dialect, table, rows = added
    upper = name == "oracle"
    snapshot = {table: {"ID", "NOTE"} if upper else {"id", "note"}}
    current = {table: {"ID", "NOTE", "SSN"} if upper else {"id", "note", "ssn"}}

    def decided(sql, grant):
        visible = {t: set(c) for t, c in grant.items()}
        return decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                            policy=AccessPolicy(policy_schema={t: set(c) for t, c in grant.items()}), adapter=adapter,
                            dialect=dialect, writes_enabled=True)

    before = rows()
    for sql in (f"INSERT INTO {table} VALUES (9, 'n9', 'WRITTEN')",
                f"INSERT INTO {table} SELECT id + 10, note, 'WRITTEN' FROM {table}"):
        verdict = decided(sql, snapshot)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)
        assert verdict.message.startswith("Unless an INSERT lists each column it writes"), verdict.message
    assert rows() == before
    listed = decided(f"INSERT INTO {table} (id, note) VALUES (7, 'n7')", snapshot)
    assert isinstance(listed, ApprovedWrite), listed
    adapter.execute(listed.target_sql)
    assert rows() == sorted([*before, (7, "n7", None)])
    every = decided(f"INSERT INTO {table} VALUES (8, 'n8', 'WRITTEN')", current)
    assert isinstance(every, ApprovedWrite), every
    adapter.execute(every.target_sql)
    after = sorted([*before, (7, "n7", None), (8, "n8", "WRITTEN")])
    assert rows() == after
    if name != "oracle":  # Oracle takes no RETURNING after a SELECT
        returned = decided(f"INSERT INTO {table} (id, note) SELECT 6, 'n6' RETURNING ssn", snapshot)
        assert isinstance(returned, Refusal) and returned.code is RefusalCode.UNKNOWN_COLUMN, returned
        assert rows() == after


@pytest.mark.parametrize("state", [*HELD, "every column granted"])
def test_on_duckdb_an_upsert_returning_the_row_it_replaced_is_refused_and_returns_nothing(state, tmp_path):
    """Through the deployment adapter: INSERT OR REPLACE keeps the replaced row's unlisted columns, and a RETURNING of
    the whole row read the held ssn back, a character at a time, where its source read no table. Refused, the row as
    it was."""
    from mnemiq.adapters.resolve import adapter_for
    from mnemiq.config import SourceSpec

    path = str(tmp_path / "upsert.duckdb")
    con = duckdb.connect(path)
    con.execute("CREATE TABLE claim (id integer PRIMARY KEY, note text, ssn text)")
    con.execute("INSERT INTO claim VALUES (1, 'n1', '123-45-6789')")
    con.close()
    adapter = adapter_for(SourceSpec(id="s", kind="duckdb", target=path, catalog="src", schema="main"), read_only=False)
    try:
        grant, policy = STATES[state] if state in STATES else (SCHEMA, {})
        visible = {t: set(c) for t, c in grant.items()}
        for returning in ("claim", "ascii(substr(claim::VARCHAR, 25, 1))", "to_json(claim)"):
            sql = f"INSERT OR REPLACE INTO claim (id, note) SELECT 1, 'n1' RETURNING {returning}"
            verdict = decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                                   policy=AccessPolicy(policy_schema=SCHEMA, **policy), adapter=adapter,
                                   dialect="duckdb", writes_enabled=True)
            assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, (sql, verdict)
        assert adapter.execute("SELECT * FROM claim") == [(1, "n1", "123-45-6789")]
    finally:
        getattr(adapter, "close", lambda: None)()


@pytest.mark.integration
@pytest.mark.skipif(not ORACLE_DSN, reason="set MNEMIQ_ORACLE_TEST_DSN to run against Oracle")
def test_on_oracle_a_table_differing_in_case_alone_is_no_stand_in_for_a_view_written():
    """Oracle's catalogue lists tables, not views: a view written with no column list, beside a table whose quoted name
    differs from the view's in case alone, has no listing of its own, and the table's says nothing about it."""
    oracledb = pytest.importorskip("oracledb")
    from mnemiq.adapters.oracle import OracleAdapter

    con = oracledb.connect(user=os.environ.get("MNEMIQ_ORACLE_TEST_USER", "appuser"),
                           password=os.environ.get("MNEMIQ_ORACLE_TEST_PASSWORD", "apppw"), dsn=ORACLE_DSN)
    run = uuid.uuid4().hex[:8].upper()
    base, view, twin = f"MQ_B_{run}", f"MQ_V_{run}", f"Mq_V_{run}"
    cursor = con.cursor()
    try:
        cursor.execute(f"CREATE TABLE {base} (ID NUMBER PRIMARY KEY, NOTE VARCHAR2(40), SSN VARCHAR2(40))")
        cursor.execute(f"CREATE VIEW {view} AS SELECT ID, NOTE, SSN FROM {base}")
        cursor.execute(f'CREATE TABLE "{twin}" (ID NUMBER, NOTE VARCHAR2(40))')
        user = cursor.execute("SELECT USER FROM dual").fetchone()[0]
        adapter = OracleAdapter.over(con, oracledb, schema=user, read_only=False)
        grant = {view: {"ID", "NOTE"}}  # the snapshot as read before SSN was added to the view
        verdict = decide_write(f"INSERT INTO {view} VALUES (9, 'n9', 'x')", grant,
                               GrantSet(frozenset(grant), writable=frozenset(grant)),
                               policy=AccessPolicy(policy_schema=grant), adapter=adapter, dialect="oracle",
                               writes_enabled=True)
        assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNKNOWN_COLUMN, verdict
        assert cursor.execute(f"SELECT COUNT(*) FROM {base}").fetchone()[0] == 0
    finally:
        for statement in (f"DROP VIEW {view}", f"DROP TABLE {base} PURGE", f'DROP TABLE "{twin}" PURGE'):
            try:
                cursor.execute(statement)
            except Exception:  # noqa: BLE001 -- not made
                pass
        con.close()


def test_on_postgresql_a_returning_query_reading_the_row_written_is_refused_and_nothing_runs():
    """PostgreSQL 16 read directly, the statement decided as PostgreSQL reads it: ssn takes a held value the INSERT
    does not give (its default), and `RETURNING (SELECT ssn)` would return it. Refused, ungranted, denied and masked
    alike, the table as it was; what the refusal stands on is run beside it, in a transaction rolled back."""
    import psycopg
    from psycopg import sql as pgsql
    from psycopg.conninfo import make_conninfo

    server, database = server_dsn(), f"m_returning_{uuid.uuid4().hex[:10]}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(database)))
    dsn = make_conninfo(server, dbname=database)
    source = None
    try:
        with psycopg.connect(dsn, autocommit=True) as con:
            con.execute("CREATE TABLE claim (id integer PRIMARY KEY, ssn text DEFAULT '987-65-4321', note text)")
            con.execute("CREATE TABLE sink (id integer, note text)")
        source = _PgSource(dsn)
        statements = ["INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING (SELECT ssn)",
                      "INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING (SELECT claim.ssn)",
                      "INSERT INTO claim (id, note) SELECT 7, 'x' RETURNING (SELECT claim::text)"]
        for state, (grant, policy) in STATES.items():
            visible = {t: set(c) for t, c in grant.items()}
            for sql in statements:
                verdict = decide_write(sql, visible, GrantSet(frozenset(visible), writable=frozenset(visible)),
                                       policy=AccessPolicy(policy_schema=SCHEMA, **policy), adapter=source,
                                       dialect="postgres", writes_enabled=True)
                assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNMODELLED_SOURCE, (state, sql)
        assert source.execute("SELECT count(*) FROM claim") == [(0,)]
        source.con.execute("BEGIN")
        try:
            assert "987-65-4321" in str(source.execute(statements[0]))
        finally:
            source.con.execute("ROLLBACK")
    finally:
        if source is not None:
            source.close()
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(database)))


def test_the_ci_job_with_a_postgresql_server_runs_this_module():
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs), runs

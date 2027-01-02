"""A write through DuckDB to a PostgreSQL table changes only the rows it names, or is refused.

DuckDB's PostgreSQL scanner changes a row by its ctid, its place in the one table that stores it, in a statement naming
the table written, and PostgreSQL applies one naming a partitioned table to every partition and one naming a table
others inherit from to every child; and it adds rows by COPY, which applies no rule (`mnemiq.sql.write_targets`). So
through the single-source adapter and through a federation an UPDATE, a DELETE and an upsert that updates are refused
on a partitioned table; those and an upsert that skips on a table others inherit from, on a foreign table and on a
view an INSTEAD OF INSERT trigger takes rows for; every write to any other view and to a materialized view; and,
whatever the table's kind, a plain INSERT and every upsert on a table with an INSERT rule, and every upsert on a table
with an UPDATE rule. Each other write the module runs lands as PostgreSQL's own does, changing exactly the rows
PostgreSQL itself changes for it: a plain INSERT into a partitioned, parent or foreign table, or into a view an INSTEAD
OF INSERT trigger takes rows for; an upsert that skips into a partitioned table; and the writes it runs on a plain
table, and on a partition or child table named directly that has no partitions or children of its own, but where a
rule of the table refuses one. Reads are unchanged. Through PostgreSQL's own driver nothing is asked.

The decider's cases run on stand-in sources. The PostgreSQL cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, in a
database of their own; without it they skip, or fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

import pytest

from mnemiq.adapters.duckdb import DuckDBAdapter
from mnemiq.adapters.federated import FederatedAdapter
from mnemiq.adapters.pg_scanner import StatementNotSent
from mnemiq.authz.grants import GrantSet
from mnemiq.config import SourceSpec
from mnemiq.contract import Column, IdentityContext, Snapshot
from mnemiq.runtime import Runtime
from mnemiq.sql.decide import decide
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import Approved, ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import server_dsn

# The kinds `target_facts` answers a table is (`mnemiq.adapters.base.TableKind`'s values, which compare equal to
# these), and the code a write it would not make as written is refused with.
ORDINARY, PARTITIONED, INHERITANCE_PARENT = "ordinary table", "partitioned", "inheritance parent"
FOREIGN, TRIGGER_VIEW, VIEW = "foreign table", "view with an insert trigger", "view"
WRITE_TARGET_UNSUPPORTED = "write_target_unsupported"

# -- the decider, on stand-in sources --------------------------------------------------------------------------------

VISIBLE = {"claim": {"id", "region", "amount"}, "ledger": {"id", "region", "amount"}}

CHANGES, UPSERT, SKIPS, ADDS = "changes", "upsert", "skips", "adds"
WRITES = {
    "update": ("UPDATE claim SET amount = 1 WHERE id = 2", CHANGES),
    "delete": ("DELETE FROM claim WHERE id = 2", CHANGES),
    "update reading another table": (
        "UPDATE claim SET amount = 1 WHERE id IN (SELECT l.id FROM ledger l)", CHANGES),
    "delete reading another table": ("DELETE FROM claim WHERE id IN (SELECT l.id FROM ledger l)", CHANGES),
    "on conflict do update": ("INSERT INTO claim (id, region, amount) VALUES (2, 'east', 7) "
                              "ON CONFLICT (id) DO UPDATE SET amount = excluded.amount", UPSERT),
    "on conflict do update where": ("INSERT INTO claim (id, region, amount) VALUES (2, 'east', 7) "
                                    "ON CONFLICT (id) DO UPDATE SET amount = excluded.amount WHERE amount > 0",
                                    UPSERT),
    "insert or replace": ("INSERT OR REPLACE INTO claim (id, region, amount) VALUES (2, 'east', 7)", UPSERT),
    "on conflict do nothing": ("INSERT INTO claim (id, region, amount) VALUES (2, 'east', 7) "
                               "ON CONFLICT (id) DO NOTHING", SKIPS),
    "on conflict with no target, do nothing": ("INSERT INTO claim (id, region, amount) VALUES (2, 'east', 7) "
                                               "ON CONFLICT DO NOTHING", SKIPS),
    "insert or ignore": ("INSERT OR IGNORE INTO claim (id, region, amount) VALUES (2, 'east', 7)", SKIPS),
    "insert values": ("INSERT INTO claim (id, region, amount) VALUES (5, 'east', 1)", ADDS),
    "insert select": ("INSERT INTO claim (id, region, amount) SELECT l.id + 10, l.region, l.amount FROM ledger l",
                      ADDS),
    "insert returning": ("INSERT INTO claim (id, region, amount) VALUES (5, 'east', 1) RETURNING id", ADDS),
    "insert by name": ("INSERT INTO claim BY NAME SELECT 5 AS id, 'east' AS region, 1 AS amount", ADDS),
}
# What each kind of table refuses: a partitioned table an UPDATE, a DELETE and an upsert that updates; a table others
# inherit from, a foreign table and a view an INSTEAD OF INSERT trigger takes rows for, those and every upsert that
# skips; any other view, and a materialized view, every write; an ordinary table nothing.
REFUSED = {ORDINARY: set(), PARTITIONED: {CHANGES, UPSERT}, INHERITANCE_PARENT: {CHANGES, UPSERT, SKIPS},
           FOREIGN: {CHANGES, UPSERT, SKIPS}, TRIGGER_VIEW: {CHANGES, UPSERT, SKIPS},
           VIEW: {CHANGES, UPSERT, SKIPS, ADDS}}
# What a rule refuses, whatever the kind: an INSERT rule every write that adds rows (COPY applies no rule); an UPDATE
# rule every upsert (PostgreSQL refuses one on a table with either).
RULED = {None: set(), "insert": {ADDS, SKIPS, UPSERT}, "update": {SKIPS, UPSERT}}
# The words each kind's refusal, and each rule's, names it by.
SAYS = {PARTITIONED: "is a PostgreSQL table with partitions", INHERITANCE_PARENT: "other tables inherit from",
        FOREIGN: "is a PostgreSQL foreign table", TRIGGER_VIEW: "is a PostgreSQL view", VIEW: "is a PostgreSQL view",
        "insert": "has an INSERT rule", "update": "has an UPDATE rule"}


def _facts(kind, rule=None, several=False):
    """What `target_facts` answers for a table of `kind` with a rule of event `rule`, built when asked: the base this
    module is first run against has no `TargetFacts`."""
    from mnemiq.adapters.base import TableKind, TargetFacts

    return TargetFacts(kind=TableKind(kind), insert_rule=rule == "insert", update_rule=rule == "update",
                       several=several)


class _Source:
    """A source writing through the scanner: `target_facts` answers `kinds` (a kind for every table, or kinds by table,
    a kind standing for its facts with no rule; or `answer` as it is) or raises `fault`, and records what it was asked;
    every proof is accepted."""

    dialect = "duckdb"

    def __init__(self, kinds=ORDINARY, fault: Exception | None = None, rule=None, answer=None) -> None:
        self.kinds, self.fault, self.rule, self.answer, self.asked = kinds, fault, rule, answer, []

    def target_facts(self, tables):
        tables = list(tables)
        self.asked.append(tables)
        if self.fault is not None:
            raise self.fault
        if self.answer is not None:
            return {t: self.answer for t in tables}
        if isinstance(self.kinds, dict):
            return {t: _facts(self.kinds[t]) for t in tables if t in self.kinds}
        return {t: _facts(self.kinds, self.rule) for t in tables}

    def execute(self, sql, timeout_s=None):
        return []

    def source_unavailable(self, exc):
        return isinstance(exc, ConnectionError)


class _NoTableKinds:
    """A source that does not write through the scanner, as PostgreSQL's own driver does not: no `target_facts`."""

    dialect = "duckdb"

    def execute(self, sql, timeout_s=None):
        return []


def _write(sql: str, source, *, visible=VISIBLE, writable=None, registry=None):
    grants = GrantSet(frozenset(visible), writable=frozenset(visible if writable is None else writable))
    return decide_write(sql, {t: set(c) for t, c in visible.items()}, grants, policy=AccessPolicy(), adapter=source,
                        writes_enabled=True, registry=registry)


@pytest.mark.parametrize("rule", list(RULED))
@pytest.mark.parametrize("kind", list(REFUSED))
@pytest.mark.parametrize("label", list(WRITES))
def test_each_write_is_refused_on_the_tables_it_would_change_other_rows_of(label, kind, rule):
    sql, meets = WRITES[label]
    source = _Source(kind, rule=rule)
    verdict = _write(sql, source)
    if meets in REFUSED[kind] | RULED[rule]:
        assert isinstance(verdict, Refusal) and verdict.code == WRITE_TARGET_UNSUPPORTED, verdict
        assert verdict.subject == "claim", verdict
        # The kind's words where the kind refuses the write, else the rule's.
        assert SAYS[kind if meets in REFUSED[kind] else rule] in verdict.message, verdict.message
    else:
        assert isinstance(verdict, ApprovedWrite), verdict
    # The source is asked once, about the table written alone.
    assert source.asked == [["claim"]], source.asked


def test_a_write_that_only_reads_a_partitioned_or_parent_table_is_approved():
    """The table written is the one asked about, never one the write reads."""
    for sql, asked in (("INSERT INTO claim (id, region, amount) SELECT l.id + 10, l.region, l.amount FROM ledger l",
                        [["claim"]]),
                       ("UPDATE claim SET amount = 1 WHERE id IN (SELECT l.id FROM ledger l)", [["claim"]]),
                       ("DELETE FROM claim WHERE id IN (SELECT l.id FROM ledger l)", [["claim"]])):
        for ledger in (PARTITIONED, INHERITANCE_PARENT, FOREIGN, TRIGGER_VIEW, VIEW):
            source = _Source({"claim": ORDINARY, "ledger": ledger})
            verdict = _write(sql, source)
            assert isinstance(verdict, ApprovedWrite), (sql, ledger, verdict)
            assert source.asked == asked, (sql, source.asked)


@pytest.mark.parametrize("dialect", ["oracle", "mysql", "spark"])
def test_an_upsert_carrying_a_hint_reads_as_one_that_changes_rows(dialect):
    """A hint may do anything, so an upsert that would only skip reads as one that changes rows once it carries one:
    refused on a partitioned table. Read on a dialect whose parser keeps a hint and the conflict clause together."""
    import sqlglot

    from mnemiq.sql.write_targets import check_write_target

    for sql in ("INSERT /*+ h */ INTO claim (id) VALUES (1) ON CONFLICT DO NOTHING",
                "INSERT /*+ h */ OR IGNORE INTO claim (id) VALUES (1)",
                "INSERT INTO claim (id) SELECT /*+ h */ 1 ON CONFLICT DO NOTHING",  # the hint in its query
                "INSERT OR IGNORE INTO claim (id) SELECT /*+ h */ 1"):
        tree = sqlglot.parse_one(sql, read=dialect)
        refusal = check_write_target(tree, "claim", _Source(PARTITIONED))
        assert isinstance(refusal, Refusal) and refusal.code == WRITE_TARGET_UNSUPPORTED, (sql, refusal)
        unhinted = sqlglot.parse_one(sql.replace("/*+ h */ ", ""), read=dialect)
        assert check_write_target(unhinted, "claim", _Source(PARTITIONED)) is None, sql


def test_a_table_the_source_does_not_report_is_refused():
    verdict = _write(WRITES["update"][0], _Source({}))
    assert isinstance(verdict, Refusal) and verdict.code == WRITE_TARGET_UNSUPPORTED, verdict
    assert "could not read from the source" in verdict.message


def test_an_answer_that_is_no_kind_of_table_is_refused():
    verdict = _write(WRITES["update"][0], _Source(answer="sequence"))
    assert isinstance(verdict, Refusal) and verdict.code == WRITE_TARGET_UNSUPPORTED, verdict
    assert "could not read from the source" in verdict.message


def test_an_answer_from_several_relations_names_none_of_them():
    """Where the name matched relations differing only in case, the refusal claims nothing about the table named."""
    verdict = _write(WRITES["update"][0], _Source(answer=_facts(PARTITIONED, several=True)))
    assert isinstance(verdict, Refusal) and verdict.code == WRITE_TARGET_UNSUPPORTED, verdict
    assert verdict.message.startswith("A relation DuckDB could bind 'claim' to is "), verdict.message
    assert SAYS[PARTITIONED] not in verdict.message
    approved = _write(WRITES["insert values"][0], _Source(answer=_facts(PARTITIONED, several=True)))
    assert isinstance(approved, ApprovedWrite), approved


def test_a_source_that_cannot_be_read_refuses_the_write():
    verdict = _write(WRITES["delete"][0], _Source(fault=RuntimeError("permission denied for pg_inherits")))
    assert isinstance(verdict, Refusal) and verdict.code == WRITE_TARGET_UNSUPPORTED, verdict
    assert "permission denied" not in verdict.message


def test_a_source_that_does_not_answer_is_unavailable_not_a_refusal_of_the_write():
    verdict = _write(WRITES["update"][0], _Source(fault=ConnectionError("server closed the connection")))
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.SOURCE_UNAVAILABLE, verdict
    assert verdict.source_detail == "server closed the connection"
    assert "server closed" not in verdict.message


@pytest.mark.parametrize("label", list(WRITES))
def test_a_source_that_does_not_write_through_the_scanner_is_asked_nothing(label):
    """PostgreSQL's own driver, and every adapter but DuckDB's, has no `target_facts`: its writes decide as before."""
    verdict = _write(WRITES[label][0], _NoTableKinds())
    assert isinstance(verdict, ApprovedWrite), verdict


def test_a_caller_who_may_not_write_the_table_learns_nothing_of_it():
    source = _Source(PARTITIONED)
    verdict = _write(WRITES["update"][0], source, writable={"ledger"})
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_WRITE, verdict
    assert source.asked == []


def test_a_federated_write_asks_about_the_table_by_its_federated_key():
    visible = {"pg.claim": {"id", "region", "amount"}, "lite.note": {"id"}}
    source = _Source({"pg.claim": PARTITIONED})
    verdict = _write("UPDATE pg.claim SET amount = 1 WHERE id = 2", source, visible=visible,
                     registry={"pg": "public", "lite": "main"})
    assert isinstance(verdict, Refusal) and verdict.code == WRITE_TARGET_UNSUPPORTED, verdict
    assert verdict.subject == "pg.claim" and source.asked == [["pg.claim"]]


def test_a_read_of_a_partitioned_table_asks_nothing():
    source = _Source(fault=AssertionError("a read asked whether a table has partitions"))
    verdict = decide("SELECT id, amount FROM claim WHERE id = 2", VISIBLE, adapter=source, dialect="duckdb",
                     target="duckdb", policy=AccessPolicy())
    assert isinstance(verdict, Approved), verdict
    assert source.asked == []


def test_the_answers_are_the_kinds_the_decider_reads_each_refused_what_the_kinds_before_it_are():
    """Every kind an adapter answers is one the decider reads, with the writes this module expects of it, and where a
    name could be several relations the adapter keeps the latest in `STRICTNESS`: so each kind there must be refused
    every write the kinds before it are."""
    from mnemiq.adapters.base import STRICTNESS, TableKind
    from mnemiq.sql.write_targets import REFUSED as DECIDED

    assert set(TableKind) == set(DECIDED) == set(STRICTNESS) == set(REFUSED)
    assert {kind: {write.value for write in writes} for kind, writes in DECIDED.items()} == REFUSED
    for earlier, later in zip(STRICTNESS, STRICTNESS[1:]):
        assert DECIDED[earlier] <= DECIDED[later], (earlier, later)


def test_a_sqlite_or_duckdb_file_keeps_no_table_under_another(tmp_path: Path):
    lite = tmp_path / "lite.sqlite"
    with sqlite3.connect(lite) as con:
        con.execute("CREATE TABLE note (id INTEGER)")
    adapter = DuckDBAdapter.sqlite(str(lite))
    assert adapter.target_facts(["note", "missing"]) == {"note": _facts(ORDINARY), "missing": _facts(ORDINARY)}
    other = tmp_path / "other.sqlite"
    with sqlite3.connect(other) as con:
        con.execute("CREATE TABLE note (id INTEGER)")
    federation = FederatedAdapter([SourceSpec(id="a", kind="sqlite", target=str(lite), catalog="a", schema="main"),
                                   SourceSpec(id="b", kind="sqlite", target=str(other), catalog="b", schema="main")])
    # A key naming no catalog the federation attaches, or no catalog at all, is absent: its caller cannot tell.
    assert federation.target_facts(["a.note", "b.note", "c.note", "note"]) == {"a.note": _facts(ORDINARY),
                                                                                  "b.note": _facts(ORDINARY)}


# -- on PostgreSQL ---------------------------------------------------------------------------------------------------

DDL = """
CREATE TABLE plain (id int PRIMARY KEY, region text, amount int);
CREATE TABLE feed (id int PRIMARY KEY, region text, amount int);
CREATE TABLE range_p (id int PRIMARY KEY, region text, amount int) PARTITION BY RANGE (id);
CREATE TABLE range_p_lo PARTITION OF range_p FOR VALUES FROM (0) TO (100);
CREATE TABLE range_p_hi PARTITION OF range_p FOR VALUES FROM (100) TO (200);
CREATE TABLE list_p (id int, region text, amount int, PRIMARY KEY (id, region)) PARTITION BY LIST (region);
CREATE TABLE list_p_east PARTITION OF list_p FOR VALUES IN ('east');
CREATE TABLE list_p_west PARTITION OF list_p FOR VALUES IN ('west');
CREATE TABLE sub_p (id int, region text, amount int, PRIMARY KEY (id, region)) PARTITION BY RANGE (id);
CREATE TABLE sub_p_mid PARTITION OF sub_p FOR VALUES FROM (0) TO (100) PARTITION BY LIST (region);
CREATE TABLE sub_p_mid_e PARTITION OF sub_p_mid FOR VALUES IN ('east');
CREATE TABLE sub_p_mid_w PARTITION OF sub_p_mid FOR VALUES IN ('west');
CREATE TABLE sub_p_hi PARTITION OF sub_p FOR VALUES FROM (100) TO (200);
CREATE TABLE inh_parent (id int PRIMARY KEY, region text, amount int);
CREATE TABLE inh_child () INHERITS (inh_parent);
CREATE VIEW v_part AS SELECT id, region, amount FROM range_p;
CREATE VIEW v_part_ctid AS SELECT ctid, id, region, amount FROM range_p;
CREATE VIEW v_plain AS SELECT id, region, amount FROM plain;
CREATE VIEW v_plain_ctid AS SELECT ctid, id, region, amount FROM plain;
CREATE VIEW v_trig AS SELECT DISTINCT id, region, amount FROM plain;
CREATE FUNCTION v_trig_insert() RETURNS trigger LANGUAGE plpgsql AS
  $$ BEGIN INSERT INTO plain VALUES (NEW.id, NEW.region, NEW.amount); RETURN NEW; END $$;
CREATE TRIGGER v_trig_insert INSTEAD OF INSERT ON v_trig FOR EACH ROW EXECUTE FUNCTION v_trig_insert();
CREATE MATERIALIZED VIEW mv AS SELECT id, region, amount FROM plain WITH NO DATA;
CREATE TABLE legacy (id int NOT NULL, region text, amount int);
CREATE TABLE legacy_lo (CHECK (id < 100)) INHERITS (legacy);
CREATE TABLE legacy_hi (CHECK (id >= 100)) INHERITS (legacy);
CREATE RULE legacy_lo_ins AS ON INSERT TO legacy WHERE (NEW.id < 100) DO INSTEAD INSERT INTO legacy_lo VALUES (NEW.*);
CREATE RULE legacy_hi_ins AS ON INSERT TO legacy WHERE (NEW.id >= 100) DO INSTEAD INSERT INTO legacy_hi VALUES (NEW.*);
CREATE TABLE closed (id int PRIMARY KEY, region text, amount int);
CREATE RULE closed_ins AS ON INSERT TO closed DO INSTEAD NOTHING;
CREATE TABLE audited (id int PRIMARY KEY, region text, amount int);
CREATE TABLE audit (id int, region text, amount int);
CREATE RULE audited_ins AS ON INSERT TO audited DO ALSO INSERT INTO audit VALUES (NEW.id, NEW.region, NEW.amount);
CREATE TABLE logged (id int PRIMARY KEY, region text, amount int);
CREATE RULE logged_upd AS ON UPDATE TO logged DO ALSO INSERT INTO audit VALUES (NEW.id, NEW.region, NEW.amount);
"""
# The tables behind the foreign tables, in a database of their own on the same server, which postgres_fdw reaches.
FAR_DDL = """
CREATE TABLE far_plain (id int PRIMARY KEY, region text, amount int);
CREATE TABLE far_part (id int PRIMARY KEY, region text, amount int) PARTITION BY RANGE (id);
CREATE TABLE far_part_lo PARTITION OF far_part FOR VALUES FROM (0) TO (100);
CREATE TABLE far_part_hi PARTITION OF far_part FOR VALUES FROM (100) TO (200);
"""
FAR_ROWS = {"far_plain": [(1, "east", 10), (2, "east", 20), (3, "west", 30)],
            "far_part_lo": [(1, "east", 10), (2, "east", 20)],
            "far_part_hi": [(101, "west", 30), (102, "west", 40)]}
FOREIGN_TABLES = {"ft_plain": "far_plain", "ft_part": "far_part"}
# The rows each table that stores rows holds, in the order they are copied in (COPY, which applies no rule), so each
# starts at the same places (ctid (0,1), (0,2)) as every other: the row each write below names shares its place with
# a row of a sibling.
ROWS = {
    "plain": [(1, "east", 10), (2, "east", 20), (3, "west", 30), (4, "west", 40)],
    "feed": [(50, "east", 500)],
    "range_p_lo": [(1, "east", 10), (2, "east", 20)],
    "range_p_hi": [(101, "west", 30), (102, "west", 40)],
    "list_p_east": [(1, "east", 10), (2, "east", 20)],
    "list_p_west": [(3, "west", 30), (4, "west", 40)],
    "sub_p_mid_e": [(1, "east", 10), (2, "east", 20)],
    "sub_p_mid_w": [(3, "west", 30), (4, "west", 40)],
    "sub_p_hi": [(101, "west", 50), (102, "west", 60)],
    "inh_parent": [(1, "east", 10), (2, "east", 20)],
    "inh_child": [(3, "west", 30), (4, "west", 40)],
    "legacy": [],  # the parent's own rows: none, but emptied and read like every table's
    "legacy_lo": [(1, "east", 10), (2, "east", 20)],
    "legacy_hi": [(101, "west", 30), (102, "west", 40)],
    "closed": [(1, "east", 10), (2, "east", 20)],
    "audited": [(1, "east", 10), (2, "east", 20)],
    "logged": [(1, "east", 10), (2, "east", 20)],
    "audit": [],
}
TABLES = ("plain", "feed", "range_p", "range_p_lo", "list_p", "sub_p", "sub_p_mid", "inh_parent", "inh_child",
          "v_part", "v_part_ctid", "v_plain", "v_plain_ctid", "v_trig", "mv", "ft_plain", "ft_part", "legacy",
          "legacy_lo", "closed", "audited", "audit", "logged")
# Each table written: the row the writes name (its key and region) and a row an INSERT adds, where it routes.
TARGETS = {
    "range_p": ((2, "east"), (50, "east"), "id"),
    "list_p": ((2, "east"), (5, "east"), "id, region"),
    "sub_p": ((2, "east"), (5, "east"), "id, region"),
    "sub_p_mid": ((2, "east"), (5, "east"), "id, region"),
    "inh_parent": ((2, "east"), (5, "east"), "id"),
    "range_p_lo": ((2, "east"), (50, "east"), "id"),
    "inh_child": ((4, "west"), (5, "west"), None),
    "plain": ((2, "east"), (5, "east"), "id"),
    "v_part": ((2, "east"), (50, "east"), "id"),
    "v_part_ctid": ((2, "east"), (50, "east"), "id"),
    "v_plain": ((2, "east"), (5, "east"), "id"),
    "v_plain_ctid": ((2, "east"), (5, "east"), "id"),
    "v_trig": ((2, "east"), (5, "east"), None),
    "mv": ((2, "east"), (5, "east"), None),
    "ft_plain": ((2, "east"), (5, "east"), None),
    "ft_part": ((2, "east"), (50, "east"), None),
    "legacy": ((2, "east"), (5, "east"), None),
    "closed": ((2, "east"), (5, "east"), "id"),
    "audited": ((2, "east"), (5, "east"), "id"),
    "logged": ((2, "east"), (5, "east"), "id"),
}
KIND = {"range_p": PARTITIONED, "list_p": PARTITIONED, "sub_p": PARTITIONED, "sub_p_mid": PARTITIONED,
        "inh_parent": INHERITANCE_PARENT, "v_part": VIEW, "v_part_ctid": VIEW, "v_plain": VIEW, "v_plain_ctid": VIEW,
        "v_trig": TRIGGER_VIEW, "mv": VIEW, "ft_plain": FOREIGN, "ft_part": FOREIGN, "legacy": INHERITANCE_PARENT}
# The rule each table has: an inheritance parent routing rows to its children by INSERT rules, a table whose INSERT
# rule does nothing instead, one whose INSERT rule also writes `audit`, and one whose UPDATE rule does.
RULE = {"legacy": "insert", "closed": "insert", "audited": "insert", "logged": "update"}


def _writes(table: str) -> dict[str, tuple[str, str, str]]:
    """Each write to `table`: (the write, what PostgreSQL is asked to measure what it means, how it meets rows). An
    upsert spelled as DuckDB spells it means the ON CONFLICT PostgreSQL spells it as."""
    (k, region), (n, new_region), key = TARGETS[table]
    out = {
        "update": (f"UPDATE {{t}} SET amount = amount + 1000 WHERE id = {k}", None, CHANGES),
        "delete": (f"DELETE FROM {{t}} WHERE id = {k}", None, CHANGES),
        "insert values": (f"INSERT INTO {{t}} (id, region, amount) VALUES ({n}, '{new_region}', 777)", None, ADDS),
        "insert select": (f"INSERT INTO {{t}} (id, region, amount) SELECT {n}, '{new_region}', amount FROM {{feed}}",
                          None, ADDS),
    }
    if key is not None:
        values = f"INSERT INTO {{t}} (id, region, amount) VALUES ({k}, '{region}', 7777)"
        rest = ", ".join(f"{c} = excluded.{c}" for c in ("region", "amount") if c not in key.split(", "))
        out |= {
            "on conflict do update": (f"{values} ON CONFLICT ({key}) DO UPDATE SET amount = excluded.amount", None,
                                      UPSERT),
            "insert or replace": (values.replace("INSERT INTO", "INSERT OR REPLACE INTO"),
                                  f"{values} ON CONFLICT ({key}) DO UPDATE SET {rest}", UPSERT),
            "on conflict do nothing": (f"{values} ON CONFLICT ({key}) DO NOTHING", None, SKIPS),
            "insert or ignore": (values.replace("INSERT INTO", "INSERT OR IGNORE INTO"),
                                 f"{values} ON CONFLICT ({key}) DO NOTHING", SKIPS),
        }
        # A key no row holds, so the row is added.
        added = f"INSERT INTO {{t}} (id, region, amount) VALUES ({n}, '{new_region}', 7777)"
        out |= {
            "on conflict do nothing, a new key": (f"{added} ON CONFLICT ({key}) DO NOTHING", None, SKIPS),
            "insert or ignore, a new key": (added.replace("INSERT INTO", "INSERT OR IGNORE INTO"),
                                            f"{added} ON CONFLICT ({key}) DO NOTHING", SKIPS),
        }
    if table == "inh_parent":  # a key only the child holds: PostgreSQL adds the row to the parent
        held = "INSERT INTO {t} (id, region, amount) VALUES (4, 'west', 7777)"
        out |= {"on conflict do nothing, a child's key": (f"{held} ON CONFLICT (id) DO NOTHING", None, SKIPS),
                "on conflict do update, a child's key": (f"{held} ON CONFLICT (id) DO UPDATE SET amount = "
                                                         "excluded.amount", None, UPSERT)}
    return out


CASES = [(table, label) for table in TARGETS for label in _writes(table)]


@pytest.fixture(scope="module")
def postgres() -> str:
    import psycopg
    from psycopg import sql as pgsql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    server = server_dsn()
    name = f"mnemiq_parent_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server, autocommit=True) as admin:
        for database in (name, _far(name)):
            admin.execute(pgsql.SQL("CREATE DATABASE {}").format(pgsql.Identifier(database)))
    try:
        dsn = make_conninfo(server, dbname=name)
        with psycopg.connect(make_conninfo(server, dbname=_far(name)), autocommit=True) as con:
            con.execute(FAR_DDL)
        with psycopg.connect(dsn, autocommit=True) as con:
            con.execute(DDL)
            # The foreign tables, through postgres_fdw from this server to itself, as the role the tests connect as.
            port = con.execute("SHOW port").fetchone()[0]
            con.execute("CREATE EXTENSION postgres_fdw")
            con.execute(pgsql.SQL("CREATE SERVER far FOREIGN DATA WRAPPER postgres_fdw OPTIONS (host '127.0.0.1', "
                                  "port {}, dbname {})").format(pgsql.Literal(port), pgsql.Literal(_far(name))))
            login = {k: v for k, v in conninfo_to_dict(server).items() if k in ("user", "password") and v}
            login.setdefault("user", con.execute("SELECT current_user").fetchone()[0])
            con.execute(pgsql.SQL("CREATE USER MAPPING FOR CURRENT_USER SERVER far OPTIONS ({})").format(
                pgsql.SQL(", ").join(pgsql.SQL("{} {}").format(pgsql.Identifier(k), pgsql.Literal(v))
                                     for k, v in login.items())))
            for local, remote in FOREIGN_TABLES.items():
                con.execute(pgsql.SQL("CREATE FOREIGN TABLE {} (id int, region text, amount int) SERVER far "
                                      "OPTIONS (table_name {})").format(pgsql.Identifier(local),
                                                                         pgsql.Literal(remote)))
        yield dsn
    finally:
        with psycopg.connect(server, autocommit=True) as admin:
            for database in (name, _far(name)):
                admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                    pgsql.Identifier(database)))


def _far(name: str) -> str:
    """The database the foreign tables of database `name` read."""
    return f"{name}_far"


def _fill(dsn: str, tables: dict) -> None:
    """Each of `tables` (a name, or a schema and a name) emptied and given its rows by COPY, so each row is back at
    its place and no rule fires."""
    import psycopg
    from psycopg import sql as pgsql

    def ident(table):
        return pgsql.Identifier(*((table,) if isinstance(table, str) else table))

    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute(pgsql.SQL("TRUNCATE {}").format(pgsql.SQL(", ").join(map(ident, tables))))
        for table, rows in tables.items():
            with con.cursor() as cur, cur.copy(pgsql.SQL("COPY {} FROM STDIN").format(ident(table))) as copy:
                for row in rows:
                    copy.write_row(row)


def _refill(dsn: str) -> None:
    """Every table of the module's database, and of the database its foreign tables read, filled again (`_fill`)."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    _fill(dsn, ROWS)
    _fill(make_conninfo(dsn, dbname=_far(conninfo_to_dict(dsn)["dbname"])), FAR_ROWS)
    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute("REFRESH MATERIALIZED VIEW mv")


def _rows(cur, tables=None) -> dict:
    """Every row each table holds, as a multiset of whole rows by table, read within `cur`'s transaction: by default
    each table of the module's database that stores rows, its own rows only, and the materialized view's and the
    foreign tables', read through them; else each of `tables` (a name, or a schema and a name), its own rows only. A
    multiset, since a table with no unique key can hold one row twice, and a write that adds the second is a change."""
    from collections import Counter

    from psycopg import sql as pgsql

    found = {}
    for table in (*ROWS, "mv", *FOREIGN_TABLES) if tables is None else tables:
        parts = (table,) if isinstance(table, str) else table
        only = "ONLY " if tables is not None or table in ROWS else ""
        found[".".join(parts)] = Counter(cur.execute(pgsql.SQL(f"SELECT id, region, amount FROM {only}{{}}").format(
            pgsql.Identifier(*parts))).fetchall())
    return found


def _changes(before: dict, after: dict) -> dict:
    """Each table whose rows differ, with the rows it no longer holds and the rows it holds anew, each sorted, a row
    held twice listed twice."""
    from collections import Counter

    out = {}
    for table in before.keys() | after.keys():
        was, now = before.get(table, Counter()), after.get(table, Counter())
        gone, new = was - now, now - was
        if gone or new:
            out[table] = (sorted(gone.elements(), key=repr), sorted(new.elements(), key=repr))
    return out


def _now(dsn: str, tables=None) -> dict:
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as con, con.cursor() as cur:
        return _rows(cur, tables)


def _meant(dsn: str, sql: str, tables=None, refill=_refill) -> dict | None:
    """The rows PostgreSQL itself changes for `sql`, in a transaction rolled back, after `refill`, read as `_rows`
    reads `tables`; None where PostgreSQL refuses it."""
    import psycopg

    refill(dsn)
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        before = _rows(cur, tables)
        try:
            cur.execute(sql)
        except psycopg.Error:
            con.rollback()
            return None
        changed = _changes(before, _rows(cur, tables))
        con.rollback()
    return changed


class _Writer:
    def __init__(self, keys):
        self._grants = GrantSet(frozenset(keys), writable=frozenset(keys))

    def grants_for(self, _identity):
        return self._grants


class _WritesEnabled:
    write_enabled = True
    source_id = "parents"
    control_dsn = None


def _runtime(adapter, prefix: str, tables=TABLES) -> Runtime:
    keys = [f"{prefix}{table}" for table in tables]
    snapshot = Snapshot(version="v1", source_id="parents", created_at="t", columns=[
        Column(id=f"{key}.{c}", object_id=key, name=c, data_type="VARCHAR" if c == "region" else "INTEGER")
        for key in keys for c in ("id", "region", "amount")])
    return Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None, authz=_Writer(keys),
                   settings=_WritesEnabled())


def _lite(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("lite") / "lite.sqlite"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE note (id INTEGER, label TEXT)")
    return str(path)


@pytest.fixture(scope="module")
def paths(postgres, tmp_path_factory):
    """The two ways mnemiq writes to an attached PostgreSQL through DuckDB, each a runtime and the prefix its tables are
    named with: the single-source adapter and a federation of the server's database and a SQLite file."""
    single = DuckDBAdapter.postgres(postgres, read_only=False, statement_timeout_s=30)
    federation = FederatedAdapter(
        [SourceSpec(id="pg", kind="postgres", target=postgres, catalog="pg", schema="public"),
         SourceSpec(id="lite", kind="sqlite", target=_lite(tmp_path_factory), catalog="lite", schema="main")],
        read_only=False, statement_timeout_s=30)
    return {"single": (single, _runtime(single, ""), ""),
            "federation": (federation, _runtime(federation, "pg."), "pg.")}


IDENTITY = IdentityContext(tenant_id="t", principal_id="writer", roles=["writer"])


@pytest.mark.parametrize("path", ["single", "federation"])
@pytest.mark.parametrize(("table", "label"), CASES, ids=[f"{t}-{w}" for t, w in CASES])
def test_a_write_through_duckdb_changes_only_the_rows_postgresql_changes_or_is_refused(postgres, paths, path, table,
                                                                                      label):
    sql, means, meets = _writes(table)[label]
    _adapter, runtime, prefix = paths[path]
    kind = KIND.get(table, ORDINARY)
    refused = meets in REFUSED[kind] | RULED[RULE.get(table)]
    meant = None if refused else _meant(postgres, (means or sql).format(t=table, feed="feed"))
    _refill(postgres)
    before = _now(postgres)
    result = runtime.write(sql.format(t=f"{prefix}{table}", feed=f"{prefix}feed"), IDENTITY)
    changed = _changes(before, _now(postgres))
    if refused:
        assert not result.approved, (result, changed)
        says = SAYS[kind] if meets in REFUSED[kind] else SAYS[RULE[table]]
        assert result.refusal.startswith(f"'{prefix}{table}' ") and says in result.refusal, result.refusal
        assert changed == {}, changed
    else:
        assert meant is not None, "PostgreSQL refuses a write this module expects approved"
        assert result.approved, result
        assert changed == meant, (changed, meant)


def test_the_scanner_changes_a_row_of_every_partition_or_child_at_the_place_named(postgres, paths):
    """What the refusal stands in front of, on the scanner this release installs: the write DuckDB is sent with nothing
    asked changes the row it names and the row a sibling stores at the same place, through a view that shows the place
    too. Were the scanner to change only the row named, this would fail, and the refusals could be narrowed. Sent to the
    adapter without a decision, it is refused by the same rule."""
    adapter, _runtime_, _prefix = paths["single"]
    for table in ("range_p", "inh_parent", "v_part_ctid"):
        _refill(postgres)
        before = _now(postgres)
        write = f"UPDATE {table} SET amount = amount + 1000 WHERE id = 2"
        with pytest.raises(StatementNotSent, match=f"{table}.* this deployment writes it through DuckDB"):
            adapter.execute(write)
        assert _changes(before, _now(postgres)) == {}
        with adapter._con.cursor() as duckdbs_own:
            duckdbs_own.execute("USE src.public")
            duckdbs_own.execute(write)
        changed = _changes(before, _now(postgres))
        # Two rows, each in a table of its own, each replaced by its updated self.
        assert len(changed) == 2 and all(len(gone) == len(new) == 1 for gone, new in changed.values()), (table,
                                                                                                         changed)


@pytest.mark.parametrize("path", ["single", "federation"])
def test_a_read_of_every_table_returns_what_postgresql_returns(postgres, paths, path):
    import psycopg

    adapter, _runtime_, _prefix = paths[path]
    qualifier = "" if path == "single" else "pg.public."  # as the decider sends a federated name
    _refill(postgres)
    with psycopg.connect(postgres, autocommit=True) as con:
        for table in TABLES:
            native = con.execute(f"SELECT id, region, amount FROM {table} ORDER BY id").fetchall()
            read = adapter.execute(f"SELECT id, region, amount FROM {qualifier}{table} ORDER BY id")
            assert read == native, table


@pytest.mark.parametrize("table", ["range_p", "inh_parent", "v_part_ctid", "ft_part", "legacy", "audited"])
def test_postgresqls_own_driver_is_asked_nothing_and_changes_the_rows_postgresql_changes(postgres, table):
    """The native path: decided for PostgreSQL through its own driver, each write here to a partitioned or parent table,
    a view, a foreign table or a table with an INSERT rule is approved as before, and runs as PostgreSQL runs it. (No
    upsert on a view or a table with a rule is sent here: PostgreSQL refuses one on the table here with a rule.)"""
    import psycopg

    from mnemiq.adapters.pg import PostgresAdapter

    keys = list(TABLES)
    grants = GrantSet(frozenset(keys), writable=frozenset(keys))
    visible = {key: {"id", "region", "amount"} for key in keys}
    native = PostgresAdapter(postgres)
    for label, (sql, _means, _meets) in _writes(table).items():
        if "or replace" in label or "or ignore" in label:
            continue  # DuckDB's spellings, which PostgreSQL does not read
        if (KIND.get(table) in (VIEW, TRIGGER_VIEW, FOREIGN) or table in RULE) and "conflict" in label:
            continue
        text = sql.format(t=table, feed="feed")
        verdict = decide_write(text, visible, grants, policy=AccessPolicy(), adapter=native, dialect="postgres",
                               target="postgres", writes_enabled=True)
        assert isinstance(verdict, ApprovedWrite), (label, verdict)
        meant = _meant(postgres, text)
        _refill(postgres)
        before = _now(postgres)
        with psycopg.connect(postgres, autocommit=True) as con:
            con.execute(verdict.target_sql)
        assert _changes(before, _now(postgres)) == meant, label


def test_a_schema_named_in_another_case_is_read_as_duckdb_binds_it(postgres, tmp_path_factory):
    """A federation registering the schema as `PUBLIC` writes `public`, which DuckDB binds without regard to case: its
    tables are read there, so a plain table's UPDATE runs and a partitioned table's is refused."""
    federation = FederatedAdapter(
        [SourceSpec(id="pg", kind="postgres", target=postgres, catalog="pg", schema="PUBLIC"),
         SourceSpec(id="lite", kind="sqlite", target=_lite(tmp_path_factory), catalog="lite", schema="main")],
        read_only=False, statement_timeout_s=30)
    assert federation.target_facts(["pg.plain", "pg.range_p", "pg.inh_parent", "lite.note", "pg.missing"]) == {
        "pg.plain": _facts(ORDINARY), "pg.range_p": _facts(PARTITIONED), "pg.inh_parent": _facts(INHERITANCE_PARENT),
        "lite.note": _facts(ORDINARY)}
    runtime = _runtime(federation, "pg.")
    _refill(postgres)
    assert runtime.write("UPDATE pg.plain SET amount = 0 WHERE id = 2", IDENTITY).approved
    assert not runtime.write("UPDATE pg.range_p SET amount = 0 WHERE id = 2", IDENTITY).approved


def test_each_source_reads_its_tables_in_the_schema_it_is_configured_for(postgres, tmp_path_factory):
    """A source configured for another schema than `public`, alone (as `adapter_for` builds it) or in a federation, is
    read there: in `books`, `plain` is partitioned and `range_p` a plain table, the other way round from `public`."""
    import psycopg

    from mnemiq.adapters.resolve import adapter_for

    with psycopg.connect(postgres, autocommit=True) as con:
        con.execute("CREATE SCHEMA books; CREATE TABLE books.plain (id int) PARTITION BY RANGE (id); "
                    "CREATE TABLE books.range_p (id int);")
    try:
        single = adapter_for(SourceSpec(id="books", kind="postgres", target=postgres, catalog="src", schema="books"))
        assert single.target_facts(["plain", "range_p"]) == {"plain": _facts(PARTITIONED), "range_p": _facts(ORDINARY)}
        federation = FederatedAdapter(
            [SourceSpec(id="pg", kind="postgres", target=postgres, catalog="pg", schema="books"),
             SourceSpec(id="lite", kind="sqlite", target=_lite(tmp_path_factory), catalog="lite", schema="main")])
        assert federation.target_facts(["pg.plain", "pg.range_p"]) == {"pg.plain": _facts(PARTITIONED),
                                                                         "pg.range_p": _facts(ORDINARY)}
    finally:
        with psycopg.connect(postgres, autocommit=True) as con:
            con.execute("DROP SCHEMA books CASCADE")


@pytest.mark.parametrize("path", ["single", "federation"])
def test_each_relation_is_read_as_its_kind(postgres, paths, path):
    """Every table of the module's database, read through each path, is the kind it is, with the rules it has; and a
    view whose INSTEAD OF trigger takes updates only is a view no insert reaches."""
    import psycopg

    with psycopg.connect(postgres, autocommit=True) as con:
        con.execute("CREATE VIEW v_upd AS SELECT DISTINCT id, region, amount FROM plain; "
                    "CREATE TRIGGER v_upd_update INSTEAD OF UPDATE ON v_upd FOR EACH ROW EXECUTE FUNCTION "
                    "v_trig_insert();")
    try:
        adapter, _runtime_, prefix = paths[path]
        names = [*TABLES, "v_upd", "range_p_hi", "list_p_east", "sub_p_mid_e", "nowhere"]
        expected = {f"{prefix}{t}": _facts(KIND.get(t, ORDINARY), RULE.get(t)) for t in names if t != "nowhere"}
        expected |= {f"{prefix}v_upd": _facts(VIEW)}
        assert adapter.target_facts([f"{prefix}{t}" for t in names]) == expected
    finally:
        with psycopg.connect(postgres, autocommit=True) as con:
            con.execute("DROP VIEW v_upd")


def test_a_name_two_relations_share_but_for_case_is_read_as_the_stricter(postgres):
    """DuckDB binds a name to the relation spelled exactly, else to one differing in the case of ASCII letters, so
    every relation it could write is read, the answer is the one a write is refused on most, a rule on any of them
    counts, and the answer says the name matched several."""
    import psycopg

    with psycopg.connect(postgres, autocommit=True) as con:
        con.execute('CREATE TABLE "Dup" (id int) PARTITION BY RANGE (id); CREATE TABLE dup (id int); '
                    'CREATE TABLE "Fam" (id int) PARTITION BY RANGE (id); CREATE TABLE fam (id int); '
                    'CREATE TABLE fam_child () INHERITS (fam); '
                    # An index is no table DuckDB binds, though a partitioned one has children: `ix`, on a partitioned
                    # table, beside a plain table `Ix`.
                    'CREATE TABLE "Ix" (id int); CREATE TABLE ixp (id int) PARTITION BY RANGE (id); '
                    'CREATE TABLE ixp_1 PARTITION OF ixp FOR VALUES FROM (0) TO (10); CREATE INDEX ix ON ixp (id); '
                    # A rule on one of two relations sharing a name but for case.
                    'CREATE TABLE "Rul" (id int); CREATE TABLE rul (id int); '
                    'CREATE RULE rul_ins AS ON INSERT TO "Rul" DO INSTEAD NOTHING;')
    try:
        adapter = DuckDBAdapter.postgres(postgres)
        assert adapter.target_facts(["dup", "Dup", "fam", "fam_child", "Ix", "rul", "nowhere"]) == {
            "dup": _facts(PARTITIONED, several=True), "Dup": _facts(PARTITIONED, several=True),
            "fam": _facts(INHERITANCE_PARENT, several=True), "fam_child": _facts(ORDINARY), "Ix": _facts(ORDINARY),
            "rul": _facts(ORDINARY, "insert", several=True)}
    finally:
        with psycopg.connect(postgres, autocommit=True) as con:
            con.execute('DROP TABLE "Dup", dup, fam_child, fam, "Fam", "Ix", ixp, "Rul", rul')


def test_a_name_relations_share_but_for_case_is_refused_naming_none_of_them(postgres):
    """Where the name written matches relations differing only in the case of ASCII letters, the refusal says a
    relation DuckDB could bind the name to is one it does not write as written, and claims nothing of the table named,
    nor names the other."""
    import psycopg

    with psycopg.connect(postgres, autocommit=True) as con:
        con.execute('CREATE TABLE "Mix" (id int, region text, amount int) PARTITION BY RANGE (id); '
                    'CREATE TABLE mix (id int, region text, amount int);')
    try:
        adapter = DuckDBAdapter.postgres(postgres, read_only=False, statement_timeout_s=30)
        snapshot = Snapshot(version="v1", source_id="parents", created_at="t", columns=[
            Column(id=f"mix.{c}", object_id="mix", name=c, data_type="VARCHAR" if c == "region" else "INTEGER")
            for c in ("id", "region", "amount")])
        runtime = Runtime(con=None, snapshot=snapshot, adapter=adapter, agent=None, embedder=None,
                          authz=_Writer(["mix"]), settings=_WritesEnabled())
        result = runtime.write("UPDATE mix SET amount = 0 WHERE id = 2", IDENTITY)
        assert not result.approved
        assert result.refusal.startswith("A relation DuckDB could bind 'mix' to is "), result.refusal
        assert "Mix" not in result.refusal and "partitions" not in result.refusal.split("(")[0], result.refusal
    finally:
        with psycopg.connect(postgres, autocommit=True) as con:
            con.execute('DROP TABLE "Mix", mix')


# -- in a database whose collation folds letters beyond ASCII --------------------------------------------------------
#
# DuckDB binds a name to the relation spelled exactly, else to one differing only in ASCII letter case: "Ö" is not read
# as "ö", nor a name holding the Kelvin sign as one holding a "k" (measured). PostgreSQL's lower() folds in the
# collation it is given, and a catalogue name's is "C", which folds ASCII letters alone, where in a database created
# with an en_US.UTF-8 locale its default collation folds "Ä" to "ä", and "İ" and the Kelvin sign to ASCII letters.

KELVIN = "Kind"  # the Kelvin sign, then "ind"
# Each table of that database: its kind, and a word for it in ASCII, for the test ids.
LOCALE_TABLES = {
    "Ä": (PARTITIONED, "A-diaeresis"), "ä": (ORDINARY, "a-diaeresis"),
    "Ö": (ORDINARY, "O-diaeresis"), "ö": (PARTITIONED, "o-diaeresis"),
    "Ø": (ORDINARY, "O-stroke-alone"),
    "İtem": (PARTITIONED, "dotted-I-tem"), "item": (ORDINARY, "item"),
    KELVIN: (PARTITIONED, "Kelvin-ind"), "kind": (ORDINARY, "kind"),
}
# Two schemas whose names differ beyond ASCII alone, each holding a `t` and a `u` of the other kind.
LOCALE_SCHEMAS = {("Ö", "t"): PARTITIONED, ("ö", "t"): ORDINARY, ("Ö", "u"): ORDINARY, ("ö", "u"): PARTITIONED}


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _locale_database() -> tuple[str, dict]:
    """The statements making `LOCALE_TABLES` and `LOCALE_SCHEMAS`, and the rows each table storing rows holds: a
    partitioned table's in two partitions of ASCII names, the row the writes below name sharing its place with a row of
    the other partition."""
    ddl, rows = ['CREATE SCHEMA "Ö"; CREATE SCHEMA "ö";'], {}
    tables = [(("public", name), kind, word) for name, (kind, word) in LOCALE_TABLES.items()]
    tables += [(key, kind, f"{LOCALE_TABLES[key[0]][1]}_{key[1]}") for key, kind in LOCALE_SCHEMAS.items()]
    for (schema, name), kind, word in tables:
        table = f"{_quoted(schema)}.{_quoted(name)}"
        if kind == ORDINARY:
            ddl.append(f"CREATE TABLE {table} (id int PRIMARY KEY, region text, amount int);")
            rows[(schema, name)] = [(1, "east", 10), (2, "east", 20)]
            continue
        lo, hi = (word.replace("-", "_").lower() + end for end in ("_lo", "_hi"))
        ddl += [f"CREATE TABLE {table} (id int PRIMARY KEY, region text, amount int) PARTITION BY RANGE (id);",
                f"CREATE TABLE {_quoted(schema)}.{lo} PARTITION OF {table} FOR VALUES FROM (0) TO (100);",
                f"CREATE TABLE {_quoted(schema)}.{hi} PARTITION OF {table} FOR VALUES FROM (100) TO (200);"]
        rows[(schema, lo)] = [(1, "east", 10), (2, "east", 20)]
        rows[(schema, hi)] = [(101, "west", 30), (102, "west", 40)]
    return "\n".join(ddl), rows


LOCALE_DDL, LOCALE_ROWS = _locale_database()
LOCALE_WRITES = {
    "update": ("UPDATE {t} SET amount = amount + 1000 WHERE id = 2", CHANGES),
    "delete": ("DELETE FROM {t} WHERE id = 2", CHANGES),
    "on conflict do update": ("INSERT INTO {t} (id, region, amount) VALUES (2, 'east', 7777) "
                              "ON CONFLICT (id) DO UPDATE SET amount = excluded.amount", UPSERT),
    "insert values": ("INSERT INTO {t} (id, region, amount) VALUES (50, 'east', 777)", ADDS),
}


@pytest.fixture(scope="module")
def postgres_utf8() -> str:
    """A database of its own, created with the en_US.UTF-8 locale (libc), holding `LOCALE_TABLES` and
    `LOCALE_SCHEMAS`. Fails, rather than passing on a database that proves nothing, where lower() there does not
    fold "Ä", "İ" and the Kelvin sign in the default collation and leave "Ä" as it is in "C"."""
    import psycopg
    from psycopg import sql as pgsql
    from psycopg.conninfo import make_conninfo

    server = server_dsn()
    name = f"mnemiq_locale_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(pgsql.SQL("CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8' LOCALE_PROVIDER libc "
                                "LOCALE 'en_US.UTF-8'").format(pgsql.Identifier(name)))
    try:
        dsn = make_conninfo(server, dbname=name)
        with psycopg.connect(dsn, autocommit=True) as con:
            folds = con.execute("SELECT lower('Ä'), lower('İtem'), lower(%s), lower('Ä' COLLATE \"C\")",
                                (KELVIN,)).fetchone()
            assert folds == ("ä", "item", "kind", "Ä"), folds
            con.execute(LOCALE_DDL)
        yield dsn
    finally:
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(pgsql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(pgsql.Identifier(name)))


def _locale_refill(dsn: str) -> None:
    _fill(dsn, LOCALE_ROWS)


@pytest.fixture(scope="module")
def locale_paths(postgres_utf8, tmp_path_factory):
    """`paths`, on the en_US.UTF-8 database's `public` schema."""
    single = DuckDBAdapter.postgres(postgres_utf8, read_only=False, statement_timeout_s=30)
    federation = FederatedAdapter(
        [SourceSpec(id="pg", kind="postgres", target=postgres_utf8, catalog="pg", schema="public"),
         SourceSpec(id="lite", kind="sqlite", target=_lite(tmp_path_factory), catalog="lite", schema="main")],
        read_only=False, statement_timeout_s=30)
    return {"single": (single, _runtime(single, "", LOCALE_TABLES), ""),
            "federation": (federation, _runtime(federation, "pg.", LOCALE_TABLES), "pg.")}


@pytest.mark.parametrize("path", ["single", "federation"])
def test_a_name_is_read_folded_as_duckdb_folds_it_whatever_the_databases_collation(locale_paths, path):
    """Each name is read as the relation DuckDB binds it to, in a database whose collation folds letters beyond
    ASCII: "Ä" as itself, not as "ä"; "Ö" as itself, not as "ö"; "Ø", which no other name folds to, as itself; "İtem"
    and the Kelvin sign's name as themselves, not as "item" and "kind"; and no name as several."""
    adapter, _runtime_, prefix = locale_paths[path]
    assert adapter.target_facts([f"{prefix}{name}" for name in LOCALE_TABLES]) == {
        f"{prefix}{name}": _facts(kind) for name, (kind, _word) in LOCALE_TABLES.items()}


@pytest.mark.parametrize("path", ["single", "federation"])
@pytest.mark.parametrize(("name", "label"), [(n, w) for n in LOCALE_TABLES for w in LOCALE_WRITES],
                         ids=[f"{LOCALE_TABLES[n][1]}-{w}" for n in LOCALE_TABLES for w in LOCALE_WRITES])
def test_a_write_to_a_name_folded_beyond_ascii_changes_what_postgresql_changes_or_is_refused(postgres_utf8,
                                                                                            locale_paths, path, name,
                                                                                            label):
    """A partitioned table beside an ordinary one whose name its own folds to in the database's collation, but not
    in DuckDB's, refuses an UPDATE, a DELETE and an upsert that updates and changes nothing; an ordinary table, beside a
    partitioned one so named or alone, takes each, changing exactly the rows PostgreSQL's own statement changes; and a
    plain INSERT lands as PostgreSQL's in either."""
    sql, meets = LOCALE_WRITES[label]
    _adapter, runtime, prefix = locale_paths[path]
    kind = LOCALE_TABLES[name][0]
    refused = meets in REFUSED[kind]
    stores = list(LOCALE_ROWS)
    meant = None if refused else _meant(postgres_utf8, sql.format(t=_quoted(name)), stores, _locale_refill)
    _locale_refill(postgres_utf8)
    before = _now(postgres_utf8, stores)
    result = runtime.write(sql.format(t=f"{prefix}{_quoted(name)}"), IDENTITY)
    changed = _changes(before, _now(postgres_utf8, stores))
    if refused:
        assert not result.approved, (result, changed)
        assert result.refusal.startswith(f"'{prefix}{name}' ") and SAYS[kind] in result.refusal, result.refusal
        assert changed == {}, changed
    else:
        assert meant, "PostgreSQL changes nothing for a write this test expects to change a row"
        assert result.approved, result
        assert changed == meant, (changed, meant)


@pytest.mark.parametrize("path", ["single", "federation"])
def test_a_schema_named_beyond_ascii_is_read_as_duckdb_binds_it(postgres_utf8, tmp_path_factory, path):
    """A source configured for schema "Ö", alone or in a federation, is read in "Ö" and not in "ö", which the
    database's collation folds "Ö" to: there `t` is partitioned and `u` an ordinary table, the other way round from
    "ö". So an UPDATE of `t` is refused and changes nothing, and an UPDATE of `u` changes what PostgreSQL's own does."""
    from mnemiq.adapters.resolve import adapter_for

    if path == "single":
        adapter = adapter_for(SourceSpec(id="umlaut", kind="postgres", target=postgres_utf8, catalog="src",
                                         schema="Ö"), read_only=False, statement_timeout_s=30)
        prefix = ""
    else:
        adapter = FederatedAdapter(
            [SourceSpec(id="pg", kind="postgres", target=postgres_utf8, catalog="pg", schema="Ö"),
             SourceSpec(id="lite", kind="sqlite", target=_lite(tmp_path_factory), catalog="lite", schema="main")],
            read_only=False, statement_timeout_s=30)
        prefix = "pg."
    assert adapter.target_facts([f"{prefix}t", f"{prefix}u"]) == {
        f"{prefix}t": _facts(LOCALE_SCHEMAS[("Ö", "t")]), f"{prefix}u": _facts(LOCALE_SCHEMAS[("Ö", "u")])}
    runtime = _runtime(adapter, prefix, ("t", "u"))
    stores = list(LOCALE_ROWS)
    _locale_refill(postgres_utf8)
    before = _now(postgres_utf8, stores)
    refused = runtime.write(f"UPDATE {prefix}t SET amount = amount + 1000 WHERE id = 2", IDENTITY)
    assert not refused.approved and SAYS[PARTITIONED] in refused.refusal, refused
    assert _changes(before, _now(postgres_utf8, stores)) == {}
    meant = _meant(postgres_utf8, 'UPDATE "Ö".u SET amount = amount + 1000 WHERE id = 2', stores, _locale_refill)
    _locale_refill(postgres_utf8)
    before = _now(postgres_utf8, stores)
    approved = runtime.write(f"UPDATE {prefix}u SET amount = amount + 1000 WHERE id = 2", IDENTITY)
    assert approved.approved, approved
    assert meant and _changes(before, _now(postgres_utf8, stores)) == meant, meant


class _Rows:
    """A cursor of the attached catalogue answering `rows`, in that order, to the statement `postgres_target_facts`
    sends."""

    def __init__(self, rows):
        self.rows, self.sent = rows, []

    def execute(self, sql):
        self.sent.append(sql)
        return self

    def fetchall(self):
        return self.rows


# Each row: the name asked, the relation's relkind, whether any table inherits from it, whether an INSTEAD OF INSERT
# trigger takes rows for it, whether an INSERT rule is on it, whether an UPDATE rule is.
def _row(relkind, inherited=False, trigger=False, insert_rule=False, update_rule=False):
    return ("t", relkind, inherited, trigger, insert_rule, update_rule)


@pytest.mark.parametrize("rows, kind, rule", [
    ([_row("r")], ORDINARY, None),
    ([_row("p", True)], PARTITIONED, None),
    ([_row("p")], PARTITIONED, None),  # partitioned, with no partition yet
    ([_row("r", True)], INHERITANCE_PARENT, None),
    ([_row("f")], FOREIGN, None),
    ([_row("f", True)], FOREIGN, None),  # a foreign table other tables inherit from
    ([_row("v", trigger=True)], TRIGGER_VIEW, None),
    ([_row("v")], VIEW, None),
    ([_row("m")], VIEW, None),
    ([_row("r", insert_rule=True)], ORDINARY, "insert"),
    ([_row("r", update_rule=True)], ORDINARY, "update"),
    ([_row("r", True, insert_rule=True)], INHERITANCE_PARENT, "insert"),
])
def test_each_relation_row_is_read_as_its_kind_and_rules(rows, kind, rule):
    from mnemiq.adapters.duckdb import postgres_target_facts

    cursor = _Rows(rows)
    assert postgres_target_facts(cursor, "src", "public", ["t", "t"]) == {"t": _facts(kind, rule)}
    assert len(cursor.sent) == 1 and "postgres_query('src'" in cursor.sent[0]
    assert postgres_target_facts(_Rows([]), "src", "public", []) == {}


@pytest.mark.parametrize("rows, kind", [
    ([_row("p", True), _row("r")], PARTITIONED),
    ([_row("r"), _row("p", True)], PARTITIONED),
    ([_row("r", True), _row("p", True)], INHERITANCE_PARENT),
    ([_row("p", True), _row("r", True)], INHERITANCE_PARENT),
    ([_row("f"), _row("r", True)], FOREIGN),
    ([_row("r", True), _row("f")], FOREIGN),
    ([_row("v", trigger=True), _row("f")], TRIGGER_VIEW),
    ([_row("f"), _row("v", trigger=True)], TRIGGER_VIEW),
    ([_row("v", trigger=True), _row("v")], VIEW),
    ([_row("v"), _row("f")], VIEW),
    ([_row("f"), _row("m")], VIEW),
])
def test_of_several_relations_a_name_matches_the_answer_is_the_stricter_whatever_their_order(rows, kind):
    from mnemiq.adapters.duckdb import postgres_target_facts

    assert postgres_target_facts(_Rows(rows), "src", "public", ["t"]) == {"t": _facts(kind, several=True)}


@pytest.mark.parametrize("rows, rules", [
    ([_row("r", insert_rule=True), _row("r")], ("insert",)),
    ([_row("r"), _row("r", insert_rule=True)], ("insert",)),
    ([_row("r", update_rule=True), _row("r")], ("update",)),
    ([_row("r"), _row("r", update_rule=True)], ("update",)),
    ([_row("r", insert_rule=True), _row("r", update_rule=True)], ("insert", "update")),
])
def test_of_several_relations_a_name_matches_a_rule_on_any_counts(rows, rules):
    from mnemiq.adapters.base import TableKind, TargetFacts
    from mnemiq.adapters.duckdb import postgres_target_facts

    assert postgres_target_facts(_Rows(rows), "src", "public", ["t"]) == {"t": TargetFacts(
        kind=TableKind.ORDINARY, insert_rule="insert" in rules, update_rule="update" in rules, several=True)}


def test_the_ci_job_with_a_postgresql_server_runs_this_module_with_the_switch_set():
    """The step that runs the declared-key tests with the server and the switch runs this module too, so its
    PostgreSQL cases run in CI and cannot pass by skipping."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1, step
    assert f"tests/{Path(__file__).name}" in step[0], step[0]

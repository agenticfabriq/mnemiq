"""A write on a row-filtered table that reads its rows is refused; a write the filter governs is approved.

An INSERT that also updates or skips the rows already in its table reads them: ON CONFLICT (DO UPDATE or DO
NOTHING), INSERT OR REPLACE, INSERT OR IGNORE, INSERT IGNORE, ON DUPLICATE KEY UPDATE, an Oracle hint. Into a table
with a row filter each is refused, whichever row it names. A plain INSERT, an INSERT ... SELECT whose source is read
through the filter, and on PostgreSQL an UPDATE or DELETE keyed to the rows the filter admits are approved, and so is
an upsert into a table with no row filter. What a write returns holds to the column policy: a masked, denied or
ungranted column, the whole row or a star in RETURNING is refused.

The DuckDB cases are also run: each approved write, on databases that differ only in the row the filter hides, must
return the same rows and leave the same rows behind, the hidden row untouched.
"""

from __future__ import annotations

import sys

import duckdb
import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import ApprovedWrite, Refusal, RefusalCode

SCHEMA = {"claim": {"id", "secret", "note"}, "sink": {"id", "note"}}
FILTER = "id <> 1"


def _upper(mapping):
    return {k.upper(): {c.upper() for c in v} for k, v in mapping.items()}


def _decide(sql: str, engine: str, *, row_filter: bool = True, masked=(), denied=(), hidden=()):
    schema = _upper(SCHEMA) if engine == "oracle" else SCHEMA
    fold = str.upper if engine == "oracle" else str
    visible = {t: set(c) - {fold(h) for h in hidden} if t == fold("claim") else set(c) for t, c in schema.items()}
    policy = AccessPolicy(
        row_filters={fold("claim"): fold(FILTER)} if row_filter else {},
        masked={(fold("claim"), fold(c)) for c in masked},
        denied={(fold("claim"), fold(c)) for c in denied},
        policy_schema={t: set(c) for t, c in schema.items()},
    )
    grants = GrantSet(frozenset(visible), writable=frozenset(visible))
    return decide_write(sql, visible, grants, policy=policy, dialect=engine, target=engine, writes_enabled=True)


_UPSERTS = [
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = claim.note || 'Y' RETURNING note",
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET id = 1 RETURNING note, secret",
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note "
    "WHERE claim.note = 'ROW1-NOTE' RETURNING id",
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note",
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note RETURNING id",
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT DO NOTHING RETURNING id",
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO NOTHING",
    "INSERT INTO claim (id, note) SELECT id, note FROM sink ON CONFLICT (id) DO UPDATE SET note = excluded.note "
    "RETURNING id, note",
    # The filter written into DO UPDATE's own WHERE: the insert is still skipped where the hidden row is.
    "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note "
    "WHERE claim.id <> 1 RETURNING id",
    # At a key the filter admits: which existing row the statement meets is the table's, not the statement's.
    "INSERT INTO claim (id, note) VALUES (2, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note RETURNING id, note",
]
_DUCKDB_ONLY = [
    "INSERT OR REPLACE INTO claim (id, note) VALUES (1, 'X')",
    "INSERT OR REPLACE INTO claim (id, note) VALUES (1, 'X') RETURNING id, note",
    "INSERT OR IGNORE INTO claim (id, note) VALUES (1, 'X') RETURNING id",
    "INSERT OR IGNORE INTO claim (id, note) VALUES (1, 'X')",
]
_REFUSED = (
    [("duckdb", sql) for sql in _UPSERTS + _DUCKDB_ONLY]
    + [("postgres", sql) for sql in _UPSERTS]
    + [("postgres", "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT ON CONSTRAINT claim_pkey "
                    "DO UPDATE SET note = excluded.note RETURNING note")]
    + [("oracle", "INSERT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM, CLAIM_PK) */ INTO CLAIM (ID, NOTE) VALUES (1, 'X')"),
       ("oracle", "INSERT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM(ID)) */ INTO CLAIM (ID, NOTE) VALUES (1, 'X')"),
       ("oracle", "INSERT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM, CLAIM_PK) */ INTO CLAIM (ID, NOTE) "
                  "SELECT ID, NOTE FROM SINK")]
    # The same reads in the spellings of engines this one decides too.
    + [("mysql", "INSERT IGNORE INTO claim (id, note) VALUES (1, 'X')"),
       ("mysql", "INSERT INTO claim (id, note) VALUES (1, 'X') ON DUPLICATE KEY UPDATE note = 'Y'"),
       ("sqlite", "INSERT OR REPLACE INTO claim (id, note) VALUES (1, 'X')"),
       ("sqlite", "INSERT OR IGNORE INTO claim (id, note) VALUES (1, 'X')"),
       ("sqlite", "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT DO NOTHING")]
)


@pytest.mark.parametrize("engine,sql", _REFUSED, ids=[f"{e}-{i}" for i, (e, _) in enumerate(_REFUSED)])
def test_an_insert_that_reads_the_rows_of_a_filtered_table_is_refused(engine, sql):
    verdict = _decide(sql, engine)
    assert isinstance(verdict, Refusal), f"approved: {getattr(verdict, 'target_sql', verdict)}"
    assert verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert verdict.subject == ("CLAIM" if engine == "oracle" else "claim")
    assert "row filter" in verdict.message
    assert "<>" not in verdict.message  # the filter itself is never shown


@pytest.mark.parametrize("sql", [
    "INSERT INTO CLAIM (ID, NOTE) SELECT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM, CLAIM_PK) */ ID, NOTE FROM SINK",
    "INSERT INTO CLAIM (ID, NOTE) (SELECT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM, CLAIM_PK) */ ID, NOTE FROM SINK)",
    "INSERT INTO CLAIM (ID, NOTE) SELECT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM(ID)) */ ID, NOTE FROM SINK",
    "INSERT /*+ PARALLEL(4) */ INTO CLAIM (ID, NOTE) SELECT ID, NOTE FROM SINK",
])
def test_a_hint_anywhere_in_an_insert_into_a_filtered_table_is_refused(sql):
    verdict = _decide(sql, "oracle")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert isinstance(_decide(sql.replace("CLAIM (ID", "SINK (ID"), "oracle"), ApprovedWrite)  # no filter there


@pytest.mark.parametrize("engine,update_or_delete", [("duckdb", False), ("postgres", True), ("oracle", False)])
def test_the_refusal_names_only_what_the_engine_accepts(engine, update_or_delete):
    sql = "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO NOTHING"
    if engine == "oracle":
        sql = "INSERT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(CLAIM, CLAIM_PK) */ INTO CLAIM (ID, NOTE) VALUES (1, 'X')"
    verdict = _decide(sql, engine)
    assert isinstance(verdict, Refusal), verdict
    assert ("UPDATE or DELETE" in verdict.message) is update_or_delete, verdict.message


@pytest.mark.parametrize("engine,sql", [
    ("duckdb", "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note"),
    ("postgres", "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO NOTHING"),
    ("duckdb", "INSERT OR REPLACE INTO claim (id, note) VALUES (1, 'X')"),
])
def test_the_same_write_with_no_row_filter_on_its_table_is_approved(engine, sql):
    assert isinstance(_decide(sql, engine, row_filter=False), ApprovedWrite)
    # A column policy alone does not make it read rows it may not.
    assert isinstance(_decide(sql, engine, row_filter=False, masked={"secret"}), ApprovedWrite)


def test_every_part_of_an_insert_but_those_that_add_rows_is_refused():
    """Which parts of an INSERT only add rows is a list; any other part the parser holds is refused, whatever it is."""
    from sqlglot import exp, parse_one

    from mnemiq.sql.rls import check_filtered_insert

    policy = AccessPolicy(row_filters={"claim": FILTER}, policy_schema=SCHEMA)
    plain = parse_one("INSERT INTO claim (id, note) VALUES (3, 'X')", read="duckdb")
    assert check_filtered_insert(plain, policy, plain.this.this) is None
    for key in exp.Insert.arg_types:
        if key in ("this", "expression"):
            continue
        for value in (exp.true(), True, []):
            tree = plain.copy()
            tree.set(key, value)
            refused = check_filtered_insert(tree, policy, tree.this.this)
            assert (refused is None) is (key in ("default", "by_name", "returning")), (key, value)
            unfiltered = AccessPolicy(policy_schema=SCHEMA)
            assert check_filtered_insert(tree, unfiltered, tree.this.this) is None, (key, value)


def test_the_write_as_rendered_is_held_to_it_too(monkeypatch):
    """A rendering that reads the table's rows where the statement as written does not is refused all the same."""
    import mnemiq.sql.decide_write as module

    real = module.read_back
    monkeypatch.setattr(module, "read_back", lambda tree, dialect, engine: real(tree, dialect, engine)
                        + " ON CONFLICT DO NOTHING")
    verdict = _decide("INSERT INTO claim (id, note) VALUES (3, 'X')", "duckdb")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert verdict.message.startswith("The statement as rendered for DuckDB is refused"), verdict.message


def test_a_refusal_names_the_table_only_to_whoever_may_write_it():
    """Without a write grant on the table, the refusal is the grant's, as for any write."""
    visible = {t: set(c) for t, c in SCHEMA.items()}
    policy = AccessPolicy(row_filters={"claim": FILTER}, policy_schema=SCHEMA)
    verdict = decide_write(
        "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO NOTHING", visible,
        GrantSet(frozenset(visible), writable=frozenset({"sink"})), policy=policy, dialect="duckdb",
        writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNAUTHORIZED_WRITE, verdict


# (engine, statement, whether it reads the filtered table, so that the filter must be in what runs)
_APPROVED = [
    ("duckdb", "INSERT INTO claim (id, note) VALUES (3, 'X')", False),
    ("duckdb", "INSERT INTO claim (id, note) VALUES (3, 'X') RETURNING id, note", False),
    ("duckdb", "INSERT INTO claim BY NAME SELECT 3 AS id, 'X' AS note", False),
    ("duckdb", "INSERT INTO claim (id, note) SELECT id + 10, note FROM claim", True),
    ("duckdb", "INSERT INTO sink (id, note) SELECT id + 10, note FROM claim RETURNING id, note", True),
    ("postgres", "UPDATE claim SET note = (SELECT min(k.note) FROM claim k) WHERE id = 2", True),
    ("postgres", "DELETE FROM claim WHERE id = 2 AND EXISTS (SELECT 1 FROM claim k WHERE k.id = 1)", True),
    ("duckdb", "INSERT INTO sink (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note "
               "RETURNING id, note", False),
    ("duckdb", "INSERT INTO sink (id, note) VALUES (1, 'X') ON CONFLICT (id) DO NOTHING RETURNING id", False),
    ("duckdb", "INSERT OR REPLACE INTO sink (id, note) VALUES (1, 'X') RETURNING id, note", False),
    ("postgres", "INSERT INTO claim (id, note) VALUES (3, 'X') RETURNING id, note", False),
    ("postgres", "INSERT INTO claim (id, note) SELECT id + 10, note FROM claim", True),
    ("postgres", "UPDATE claim SET note = 'Y' WHERE id IN (1, 2) RETURNING id, note", True),
    ("postgres", "DELETE FROM claim WHERE id IN (1, 2) RETURNING id, note", True),
    ("postgres", "INSERT INTO sink (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note",
     False),
    ("oracle", "INSERT INTO CLAIM (ID, NOTE) VALUES (3, 'X')", False),
    ("oracle", "INSERT INTO CLAIM (ID, NOTE) SELECT ID + 10, NOTE FROM CLAIM", True),
    ("oracle", "INSERT /*+ IGNORE_ROW_ON_DUPKEY_INDEX(SINK, SINK_PK) */ INTO SINK (ID, NOTE) VALUES (1, 'X')", False),
]


@pytest.mark.parametrize("engine,sql,reads", _APPROVED, ids=[f"{e}-{i}" for i, (e, _, _) in enumerate(_APPROVED)])
def test_a_write_the_filter_governs_is_approved(engine, sql, reads):
    verdict = _decide(sql, engine)
    assert isinstance(verdict, ApprovedWrite), verdict
    assert (FILTER in verdict.target_sql.lower()) is reads, verdict.target_sql


_RETURNING = [
    "INSERT INTO claim (id, note) VALUES (3, 'X') RETURNING secret",
    "UPDATE claim SET note = 'Y' WHERE id = 2 RETURNING secret",
    "DELETE FROM claim WHERE id = 2 RETURNING upper(secret)",
    "INSERT INTO claim (id, note) VALUES (2, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note RETURNING secret",
    "DELETE FROM claim WHERE id = 2 RETURNING (SELECT max(k.secret) FROM claim k)",
]


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", _RETURNING + ["INSERT OR REPLACE INTO claim (id, note) VALUES (2, 'X') RETURNING secret"])
@pytest.mark.parametrize("policy", ["masked", "denied", "hidden"])
def test_returning_holds_to_the_column_policy(engine, sql, policy):
    if engine == "postgres" and "OR REPLACE" in sql:
        pytest.skip("DuckDB's spelling")
    verdict = _decide(sql, engine, row_filter=False, **{policy: {"secret"}})
    assert isinstance(verdict, Refusal), verdict
    assert verdict.code in (RefusalCode.UNAUTHORIZED_COLUMN, RefusalCode.UNKNOWN_COLUMN), verdict


# A filter holding a value its caller is not shown, and whose text no refusal shows.
_MARKED = "id <> 1 AND pg_catalog.btrim(note, 'tenant-x9') <> ''"


@pytest.mark.parametrize("engine,sql", _REFUSED + [(e, s) for e, s, _ in _APPROVED]
                         + [(e, s) for e in ("duckdb", "postgres", "oracle") for s in _RETURNING])
def test_no_refusal_shows_the_text_of_the_filter(monkeypatch, engine, sql):
    monkeypatch.setattr(sys.modules[__name__], "FILTER", _MARKED)
    for kwargs in ({}, {"masked": {"secret"}}, {"denied": {"secret"}}, {"hidden": {"secret"}}):
        verdict = _decide(sql, engine, **kwargs)
        if isinstance(verdict, Refusal):
            message = verdict.message.lower()
            assert "tenant-x9" not in message and _MARKED.lower() not in message, verdict.message


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
@pytest.mark.parametrize("sql", [
    "UPDATE claim SET note = 'Y' WHERE id = 2 RETURNING claim",
    "UPDATE claim SET note = 'Y' WHERE id = 2 RETURNING CAST(claim AS TEXT)",
    "DELETE FROM claim WHERE id = 2 RETURNING to_json(claim)",
    "INSERT INTO claim (id, note) VALUES (3, 'X') RETURNING claim",
    "UPDATE claim SET note = 'Y' WHERE id = 2 RETURNING *",
])
def test_returning_never_reads_the_whole_row(engine, sql):
    verdict = _decide(sql, engine, row_filter=False, masked={"secret"})
    assert isinstance(verdict, Refusal), verdict


# -- run: two databases that differ only in the row the filter hides ---------------------------------------------

_STATES = {
    "stored": [(1, "ROW1-SECRET", "ROW1-NOTE"), (2, "ROW2-SECRET", "ROW2-NOTE")],
    "altered": [(1, "ALTERED-SECRET", "ALTERED-NOTE"), (2, "ROW2-SECRET", "ROW2-NOTE")],
    "absent": [(2, "ROW2-SECRET", "ROW2-NOTE")],
}


def _run(state: str, sql: str):
    con = duckdb.connect()
    con.execute("CREATE TABLE claim (id INT PRIMARY KEY, secret VARCHAR, note VARCHAR)")
    con.execute("CREATE TABLE sink (id INT PRIMARY KEY, note VARCHAR)")
    con.executemany("INSERT INTO claim VALUES (?, ?, ?)", _STATES[state])
    con.execute("INSERT INTO sink VALUES (1, 'SINK')")
    try:
        returned = sorted(con.execute(sql).fetchall())
    except duckdb.Error as exc:  # an error is an answer too: compared like the rows
        returned = type(exc).__name__
    hidden = _STATES[state][0] if state != "absent" else None
    claim = con.execute("SELECT id, secret, note FROM claim ORDER BY id").fetchall()
    rest = [row for row in claim if row != hidden]
    untouched = hidden is None or hidden in claim
    return returned, rest, con.execute("SELECT * FROM sink ORDER BY id").fetchall(), untouched


@pytest.mark.parametrize("sql", [c[1] for c in _REFUSED + _APPROVED if c[0] == "duckdb"])
def test_every_approved_write_runs_alike_whatever_the_hidden_row_holds(sql):
    verdict = _decide(sql, "duckdb")
    if isinstance(verdict, Refusal):
        return
    runs = {state: _run(state, verdict.target_sql) for state in _STATES}
    assert all(untouched for *_, untouched in runs.values()), f"the hidden row changed: {runs}"
    seen = {state: run[:3] for state, run in runs.items()}
    assert len({repr(v) for v in seen.values()}) == 1, f"{verdict.target_sql}\n{seen}"

"""An UPDATE or DELETE of a row-filtered table runs alike whatever the rows the filter hides hold, or is refused.

On PostgreSQL such a write is accepted with its own SET, WHERE and RETURNING, each column named by its table's name or
alias alone. Decided under a row filter of each shape a filter takes -- a plain comparison, an IN over a subquery, a
correlated EXISTS, a scalar subquery, an OR with a subquery -- each write below has the same outcome, returns the same
rows and leaves the same rows whatever the rows the filter hides hold, with a row the filter admits and with none,
and never changes one of them; so does a condition over each function sqlglot prints for PostgreSQL with one argument.
The PostgreSQL cases run on the server MNEMIQ_TEST_PG_KEYS_DSN names, in temporary tables; without it they skip, or
fail where MNEMIQ_TEST_PG_KEYS_REQUIRED is 1 (`tests/pg_server.py`).

Refused on a filtered table: on PostgreSQL, a write that joins other tables to it (UPDATE ... FROM, DELETE ... USING)
or names a column with its schema or catalog, a field of one or a function with its schema; on every other engine,
DuckDB and Oracle among them, every UPDATE or DELETE of it. These rules hold the statement as written, never the
filters of the tables it reads, and no refusal shows a filter's text. A plain INSERT into it is accepted on DuckDB and
runs alike too.
"""

from __future__ import annotations

import duckdb
import pytest
import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from mnemiq.authz.grants import GrantSet
from mnemiq.sql.decide_write import decide_write
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.verdict import ApprovedWrite, Refusal, RefusalCode
from tests.pg_server import DSN_VARIABLE, REQUIRED_VARIABLE, server_dsn

SCHEMA = {"claim": {"id", "region", "amount", "note", "secret"}, "sink": {"id", "note"},
          "entitlement": {"id", "who", "badge"}}
VISIBLE = {t: set(c) for t, c in SCHEMA.items() if t != "entitlement"}  # the filters read it; the caller may not

FILTERS = [
    "id <> 1 AND region = 'west'",
    "id IN (SELECT e.id FROM entitlement e WHERE e.who = 'r')",
    "EXISTS (SELECT 1 FROM entitlement e WHERE e.who = 'r' AND region = 'west')",
    "region = (SELECT max('west') FROM entitlement e WHERE e.who = 'r')",
    "region = 'west' OR id IN (SELECT e.id FROM entitlement e WHERE e.who = 'nobody')",
]
WRITES = [
    "UPDATE claim SET note = 'Y' WHERE CAST(amount AS INTEGER) > 0 RETURNING id, note",
    "DELETE FROM claim WHERE CAST(amount AS INTEGER) > 0 RETURNING id",
    "UPDATE claim SET note = 'Y' WHERE CAST(CASE WHEN note = 'ROW1-NOTE' THEN 'x' ELSE '1' END AS INTEGER) = 1",
    "UPDATE claim SET note = 'Y' WHERE (SELECT count(*) FROM sink s WHERE s.id = CAST(claim.amount AS INTEGER)) >= 0",
    "DELETE FROM claim WHERE EXISTS (SELECT 1 FROM sink s WHERE s.id = CAST(claim.amount AS INTEGER)) OR claim.id > 0",
    "UPDATE claim SET note = 'Y' WHERE CAST(amount AS INTEGER) IN (SELECT id FROM sink)",
    "UPDATE claim SET note = 'Y' WHERE (SELECT min(s.note) FROM sink s WHERE s.id = CAST(claim.amount AS INTEGER)) "
    "IS NULL OR claim.id > 0",
    "UPDATE claim SET note = CAST(CAST(amount AS INTEGER) AS VARCHAR) WHERE id > 0",
    "UPDATE claim SET note = 'Y' WHERE id > 0 RETURNING CAST(amount AS INTEGER)",
    "UPDATE claim SET note = (SELECT s.note FROM sink s WHERE s.id = CAST(claim.amount AS INTEGER)) WHERE id > 0",
    "UPDATE claim AS c SET note = 'Y' WHERE CAST(c.amount AS INTEGER) > 0 RETURNING c.id",
    "DELETE FROM claim WHERE 10 / (CASE WHEN note = 'ROW1-NOTE' THEN 0 ELSE 1 END) > 0",
    "UPDATE claim SET note = 'Y' WHERE chr(CASE WHEN note = 'ROW1-NOTE' THEN -1 ELSE 65 END) <> ''",
    "DELETE FROM claim WHERE chr(CASE WHEN note = 'ROW1-NOTE' THEN -1 ELSE 65 END) <> ''",
    "UPDATE claim SET note = 'Y' WHERE to_timestamp(CASE WHEN note = 'ROW1-NOTE' THEN 'x' ELSE '2020' END, 'YYYY') "
    "IS NOT NULL",
    "UPDATE claim SET note = 'Y' WHERE substring(note, 1, CASE WHEN note = 'ROW1-NOTE' THEN -1 ELSE 1 END) <> ''",
    "UPDATE claim SET note = 'Y' WHERE 1 / (SELECT 0) = 1",
    "DELETE FROM claim WHERE CAST((SELECT 'x') AS INTEGER) = 1 RETURNING id",
    "UPDATE claim SET note = 'Y' WHERE CAST((SELECT min(s.note) FROM sink s) AS INTEGER) > 0",
    "UPDATE claim SET note = 'Y' WHERE id > 0 AND 1 / (SELECT count(*) - count(*) FROM sink s) = 1",
    "UPDATE claim SET note = CAST(1 / (SELECT 0) AS VARCHAR) WHERE id > 0",
    "UPDATE claim SET note = 'Y' WHERE id > 0 RETURNING 1 / (SELECT 0)",
]
# A schema- or catalog-qualified column, in each place a write names one.
QUALIFIED = [
    "UPDATE claim SET note = 'Y' WHERE CAST(public.claim.amount AS INTEGER) > 0",
    "UPDATE claim SET note = 'Y' WHERE id = 2 AND CAST(CASE WHEN probe.public.claim.note = 'ROW1-NOTE' THEN 'x' "
    "ELSE '1' END AS INTEGER) = 1",
    "DELETE FROM claim WHERE CAST(CASE WHEN public.claim.note = 'ROW1-NOTE' THEN 'x' ELSE '1' END AS INTEGER) = 1 "
    "RETURNING id",
    "UPDATE claim SET note = 'Y' WHERE EXISTS (SELECT 1 FROM sink s WHERE s.id = CAST(public.claim.amount AS INTEGER))",
    "UPDATE claim SET note = public.claim.note WHERE id = 2",
    "UPDATE claim SET note = 'Y' WHERE id = 2 RETURNING public.claim.id",
]
# Filters that name a column with its schema, call a function with its schema or read a field of a column, which the
# statement as written does not:
# on a table the write reads (SINK_FILTERS), and on the table written, read again in a subquery (TARGET_FILTERS).
# MARKER stands for a value a filter holds that its caller is not shown.
MARKER = "tenant-x9"
SINK_FILTERS = [
    f"id IN (SELECT e.id FROM entitlement e WHERE pg_catalog.btrim(e.who, '{MARKER}') = 'r')",
    f"id IN (SELECT e.id FROM entitlement e WHERE (e.badge).f = '{MARKER}')",
    f"pg_catalog.btrim(note, '{MARKER}') = 'S2'",
    "id IN (SELECT entitlement.id FROM entitlement WHERE pg_temp.entitlement.who = 'r')",
]
TARGET_FILTERS = [
    f"pg_catalog.btrim(region, '{MARKER}') = 'west'",
    f"EXISTS (SELECT 1 FROM entitlement e WHERE (e.badge).f = '{MARKER}' AND region = 'west')",
    f"id IN (SELECT e.id FROM entitlement e WHERE pg_catalog.btrim(e.who, '{MARKER}') = 'r')",
    f"id IN (SELECT e.id FROM entitlement e WHERE (e.badge).f = '{MARKER}')",
    "id IN (SELECT entitlement.id FROM entitlement WHERE pg_temp.entitlement.who = 'r')",
]
READS_SINK = [
    "UPDATE claim SET note = 'Y' WHERE id IN (SELECT id FROM sink)",
    "UPDATE claim SET note = (SELECT min(s.note) FROM sink s) WHERE id > 0 RETURNING id, note",
    "DELETE FROM claim WHERE EXISTS (SELECT 1 FROM sink s WHERE s.id = claim.id) RETURNING id",
]
READS_TARGET = [
    "UPDATE claim SET note = 'Y' WHERE id IN (SELECT k.id FROM claim k)",
    "UPDATE claim SET note = (SELECT min(k.note) FROM claim k) WHERE id > 0 RETURNING id, note",
    "DELETE FROM claim WHERE EXISTS (SELECT 1 FROM claim k WHERE k.id = claim.id) RETURNING id",
]
# Over the rows of the table written read again in a subquery, under the filters of TARGET_FILTERS that test the row
# itself or a correlated EXISTS.
READS_TARGET_CONVERTING = [
    "UPDATE claim SET note = 'Y' WHERE id IN (SELECT k.id FROM claim k WHERE CAST(k.amount AS INTEGER) > 0)",
    "DELETE FROM claim WHERE EXISTS (SELECT 1 FROM claim k WHERE k.id = claim.id AND CAST(k.amount AS INTEGER) > 0)",
]
POLICY_TEXT = ([({"claim": f, "sink": s}, sql) for f in FILTERS[:2] for s in SINK_FILTERS for sql in READS_SINK]
               + [({"claim": f}, sql) for f in TARGET_FILTERS for sql in READS_TARGET]
               + [({"claim": f}, sql) for f in TARGET_FILTERS[:2] for sql in READS_TARGET_CONVERTING])


def _one_argument_functions() -> list[str]:
    """Each function sqlglot knows that takes one argument, printed for PostgreSQL over `amount`."""
    printed = set()
    for function in exp.ALL_FUNCTIONS:
        if [key for key, required in function.arg_types.items() if required] != ["this"]:
            continue
        try:
            printed.add(function(this=exp.column("amount")).sql(dialect="postgres",
                                                                unsupported_level=ErrorLevel.RAISE))
        except Exception:  # noqa: BLE001 -- a function PostgreSQL cannot print is no case here
            continue
    return sorted(text for text in printed if "amount" in text)


FUNCTIONS = _one_argument_functions()
# The visible row, 2, and the rows the filters hide, 1 and 3 to 12, in each state; each state with the visible row
# and without it, compared within each group.
VISIBLE_ROW = (2, "west", "10", "ROW2-NOTE", "ROW2-SECRET")
HIDDEN = {
    "stored": [(1, "east", "hidden", "ROW1-NOTE", "ROW1-SECRET")]
              + [(i, "east", f"hidden_{i}", "H-NOTE", "H-SECRET") for i in range(3, 13)],
    "altered": [(1, "east", "20", "ALT-NOTE", "ALT-SECRET")] + [(i, "east", "20", "H-NOTE", "H-SECRET")
                                                                for i in range(3, 13)],
    "absent": [],
}
GROUPS = {"with a visible row": True, "with none": False}
STATES = {(group, hidden): (visible, rows) for group, visible in GROUPS.items() for hidden, rows in HIDDEN.items()}


def _decide(sql: str, engine: str, row_filter: str):
    return _decide_under(sql, engine, {"claim": row_filter})


def _decide_under(sql: str, engine: str, filters: dict[str, str]):
    policy = AccessPolicy(row_filters=filters, policy_schema={t: set(c) for t, c in SCHEMA.items()})
    grants = GrantSet(frozenset(VISIBLE), writable=frozenset(VISIBLE))
    return decide_write(sql, {t: set(c) for t, c in VISIBLE.items()}, grants, policy=policy, dialect=engine,
                        target=engine, writes_enabled=True)


class _Database:
    """Tables claim, sink and entitlement, filled in a state by `fill`: in process on DuckDB, temporary on PostgreSQL."""

    def __init__(self, engine: str):
        self.engine = engine
        if engine == "duckdb":
            self.con, self.error = duckdb.connect(), duckdb.Error
        else:
            import psycopg

            self.con, self.error = psycopg.connect(server_dsn(), autocommit=True), psycopg.Error

    def run(self, sql: str):
        cursor = self.con.execute(sql)
        return cursor.fetchall() if cursor.description else None

    def fill(self, state):
        """The tables made anew for `state`, so that one never filled is as a new table is."""
        visible, hidden = STATES[state]
        postgres = self.engine == "postgres"
        temporary = "TEMPORARY " if postgres else ""
        schema = "pg_temp." if postgres else ""  # never a table or type of the server's own
        for table in ("claim", "sink", "entitlement"):
            self.run(f"DROP TABLE IF EXISTS {schema}{table}")
        if postgres:
            self.run("DROP TYPE IF EXISTS pg_temp.badge")
            self.run("CREATE TYPE pg_temp.badge AS (f VARCHAR)")
        self.run(f"CREATE {temporary}TABLE claim (id INT PRIMARY KEY, region VARCHAR, amount VARCHAR, "
                 "note VARCHAR, secret VARCHAR)")
        self.run(f"CREATE {temporary}TABLE sink (id INT PRIMARY KEY, note VARCHAR)")
        badge = "pg_temp.badge" if postgres else "STRUCT(f VARCHAR)"
        self.run(f"CREATE {temporary}TABLE entitlement (id INT, who VARCHAR, badge {badge})")
        self.run("INSERT INTO entitlement VALUES (2, 'r', {})".format(
            f"ROW('{MARKER}')" if postgres else f"{{'f': '{MARKER}'}}"))
        self.run("INSERT INTO sink VALUES (1, 'S1'), (2, 'S2'), (10, 'S10'), (20, 'S20')")
        for row in ([VISIBLE_ROW] if visible else []) + hidden:
            self.run("INSERT INTO claim VALUES ({}, '{}', '{}', '{}', '{}')".format(*row))
        if self.engine == "postgres":
            self.run("ANALYZE claim")
            self.run("ANALYZE sink")
            self.run("ANALYZE entitlement")

    def outcome(self, state, sql: str):
        self.fill(state)
        hidden = STATES[state][1]
        try:
            outcome = ("ok", sorted(map(repr, self.run(sql) or [])))
        except self.error as exc:  # compared like the rows
            outcome = ("error", type(exc).__name__)
        rows = [tuple(r) for r in self.run("SELECT id, region, amount, note, secret FROM claim ORDER BY id")]
        return outcome, [r for r in rows if r not in hidden], all(r in rows for r in hidden)


@pytest.fixture(scope="module")
def postgres():
    db = _Database("postgres")
    yield db
    db.con.close()


def _alike(db: _Database, sql: str):
    for group in GROUPS:
        runs = {state: db.outcome(state, sql) for state in STATES if state[0] == group}
        assert all(intact for *_, intact in runs.values()), f"a hidden row changed: {sql}\n{runs}"
        seen = {state: run[:2] for state, run in runs.items()}
        assert len({repr(v) for v in seen.values()}) == 1, f"{sql}\n{seen}"


@pytest.mark.parametrize("row_filter", FILTERS)
@pytest.mark.parametrize("sql", WRITES)
def test_a_filtered_write_on_postgresql_runs_alike_whatever_the_hidden_rows_hold(postgres, row_filter, sql):
    verdict = _decide(sql, "postgres", row_filter)
    assert isinstance(verdict, ApprovedWrite), verdict
    _alike(postgres, verdict.target_sql)


@pytest.mark.parametrize("function", FUNCTIONS)
def test_a_condition_over_any_function_runs_alike_on_postgresql(postgres, function):
    sql = f"UPDATE claim SET note = 'Y' WHERE ({function} IS NULL) IS NOT NULL RETURNING id"
    for row_filter in (FILTERS[0], FILTERS[2]):
        verdict = _decide(sql, "postgres", row_filter)
        if isinstance(verdict, ApprovedWrite):
            _alike(postgres, verdict.target_sql)


@pytest.mark.parametrize("sql", QUALIFIED)
def test_a_column_named_with_its_schema_is_refused_on_a_filtered_table(sql):
    verdict = _decide(sql, "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "table's name or alias" in verdict.message


@pytest.mark.parametrize("sql", ["UPDATE claim SET note = 'Y' WHERE (claim.note).f = 'a'",
                                 "DELETE FROM claim WHERE (note).f = 'a'"])
def test_a_field_of_a_column_is_refused_on_a_filtered_table(sql):
    """A dotted path past a column is refused as a column named with more than its table is."""
    verdict = _decide(sql, "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "table's name or alias" in verdict.message


@pytest.mark.parametrize(("filters", "sql"), POLICY_TEXT)
def test_a_filter_calling_a_function_with_its_schema_or_reading_a_field_is_not_held_to_the_callers_names(filters,
                                                                                                         sql):
    """The naming rules hold the statement as its caller wrote it, and never the filters of the tables it reads: on
    another table the write reads, or on the table written, read again in a subquery."""
    verdict = _decide_under(sql, "postgres", filters)
    assert isinstance(verdict, ApprovedWrite), verdict


@pytest.mark.parametrize(("filters", "sql"), POLICY_TEXT)
def test_a_write_under_a_filter_calling_a_function_with_its_schema_or_reading_a_field_runs_alike(postgres, filters,
                                                                                                 sql):
    verdict = _decide_under(sql, "postgres", filters)
    assert isinstance(verdict, ApprovedWrite), verdict
    _alike(postgres, verdict.target_sql)


@pytest.mark.parametrize("row_filter", TARGET_FILTERS)
@pytest.mark.parametrize("sql", ["UPDATE claim SET note = 'Y' WHERE pg_catalog.lower(note) = 'x'",
                                 "DELETE FROM claim WHERE (claim.note).f = 'a'", QUALIFIED[0]])
def test_the_callers_own_names_are_still_held_to_the_rules_under_such_a_filter(row_filter, sql):
    verdict = _decide(sql, "postgres", row_filter)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert MARKER not in verdict.message, verdict.message


def test_a_filter_reading_a_table_named_like_the_filtered_copy_is_refused():
    """A table the filter of a table the write reads names like the keyed write's own WITH query would be read as it."""
    visible = {**VISIBLE, "mnemiq_keys": {"id"}}
    policy = AccessPolicy(row_filters={"claim": FILTERS[0], "sink": "id IN (SELECT m.id FROM mnemiq_keys m)"},
                          policy_schema={**SCHEMA, "mnemiq_keys": {"id"}})
    verdict = decide_write("UPDATE claim SET note = 'Y' WHERE id IN (SELECT id FROM sink)", visible,
                           GrantSet(frozenset(visible), writable=frozenset(visible)), policy=policy,
                           dialect="postgres", writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "needs for itself" in verdict.message and "mnemiq_keys m" not in verdict.message, verdict.message


@pytest.mark.parametrize("sql", ["UPDATE claim SET note = 'Y'", "DELETE FROM claim"])
def test_a_filtered_write_with_no_where_is_refused_where_it_reaches_the_filter(sql):
    """The deciders refuse such a write before the filter is applied; applied to it, the filter refuses it too."""
    from mnemiq.sql.rls import apply_row_filters_to_write

    tree = sqlglot.parse_one(sql, read="postgres")
    policy = AccessPolicy(row_filters={"claim": FILTERS[0]}, policy_schema={t: set(c) for t, c in SCHEMA.items()})
    verdict, narrowed = apply_row_filters_to_write(tree, policy, {t: set(c) for t, c in VISIBLE.items()},
                                                   tree.find(exp.Table), dialect="postgres")
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "WHERE" in verdict.message and narrowed == [], verdict.message


def _policy_text(row_filter: str, sql: str) -> set[str]:
    """What of `row_filter` a refusal must never show, less what the statement writes itself: the filter whole, each
    string in it, each call or field it writes with a dot and each column it names with its schema."""
    tree = sqlglot.parse_one(row_filter, read="postgres")
    pieces = {row_filter} | {node.sql(dialect="postgres") for node in tree.find_all(exp.Dot)}
    pieces |= {column.sql(dialect="postgres") for column in tree.find_all(exp.Column)
               if column.args.get("db") or column.args.get("catalog")}
    pieces |= {literal.this for literal in tree.find_all(exp.Literal) if literal.is_string and len(literal.this) > 1}
    return {piece for piece in pieces if piece.lower() not in sql.lower()}


def _every_decided_case():
    """Every (filters, statement) this module decides: each write under each filter on the table written, and each
    write of POLICY_TEXT under its own filters."""
    statements = WRITES + QUALIFIED + READS_SINK + READS_TARGET + READS_TARGET_CONVERTING + [
        "UPDATE claim SET note = 'Y' WHERE pg_catalog.lower(note) = 'x'", "DELETE FROM claim WHERE (note).f = 'a'",
        "UPDATE claim SET note = s.note FROM sink s WHERE s.id = CAST(claim.amount AS INTEGER)",
        "DELETE FROM claim USING sink s WHERE s.id = CAST(claim.amount AS INTEGER)",
        "INSERT INTO claim (id, note) VALUES (1, 'X') ON CONFLICT (id) DO UPDATE SET note = excluded.note"]
    return [({"claim": f}, sql) for f in FILTERS + TARGET_FILTERS for sql in statements] + POLICY_TEXT


@pytest.mark.parametrize("engine", ["postgres", "duckdb", "oracle"])
def test_no_refusal_shows_the_text_of_a_filter(engine):
    shown = []
    for filters, sql in _every_decided_case():
        verdict = _decide_under(sql, engine, filters)
        if isinstance(verdict, Refusal):
            shown += [(piece, sql, verdict.message) for f in filters.values() for piece in _policy_text(f, sql)
                      if piece.lower() in verdict.message.lower()]
    assert not shown, shown[:5]


def test_a_column_named_with_its_schema_is_approved_where_the_table_has_no_filter():
    policy = AccessPolicy(row_filters={"sink": "id > 0"}, policy_schema={t: set(c) for t, c in SCHEMA.items()})
    verdict = decide_write(QUALIFIED[0], VISIBLE, GrantSet(frozenset(VISIBLE), writable=frozenset(VISIBLE)),
                           policy=policy, dialect="postgres", writes_enabled=True)
    assert isinstance(verdict, ApprovedWrite), verdict


def test_a_column_the_copy_does_not_bind_is_refused(monkeypatch):
    """Every column the keyed write's own condition names binds to the copy of the admitted rows, by the guard's own
    reading of the statement; a rewrite under which one would bind to the table written is refused."""
    import mnemiq.sql.rls as rls

    real = rls._keyed_to_the_filtered_rows

    def renamed(*args, **kwargs):
        where, (copy, keys) = real(*args, **kwargs)
        keys.this.args["from_"].this.set("alias", exp.TableAlias(this=exp.to_identifier("elsewhere")))
        return where, (copy, keys)

    monkeypatch.setattr(rls, "_keyed_to_the_filtered_rows", renamed)
    verdict = _decide("UPDATE claim SET note = 'Y' WHERE claim.amount = '10'", "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "cannot be told to belong" in verdict.message, verdict.message


def test_a_read_of_the_table_written_left_unwrapped_in_the_keyed_condition_is_refused(monkeypatch):
    """A rewrite leaving a read of the filtered table itself in the keyed write's condition, outside the copy and
    outside the policy's derived table, is refused by the same check."""
    import mnemiq.sql.rls as rls

    real = rls._keyed_to_the_filtered_rows

    def unwrapped(*args, **kwargs):
        where, (copy, keys) = real(*args, **kwargs)
        picked = keys.this
        picked.set("where", exp.Where(this=exp.and_(picked.args["where"].this,
                                                    sqlglot.parse_one("2 IN (SELECT k.id FROM claim AS k)",
                                                                      read="postgres"))))
        return where, (copy, keys)

    monkeypatch.setattr(rls, "_keyed_to_the_filtered_rows", unwrapped)
    verdict = _decide("UPDATE claim SET note = 'Y' WHERE amount = '10'", "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "cannot be told to belong" in verdict.message, verdict.message


@pytest.mark.parametrize("engine", ["duckdb", "sqlite", "mysql"])
@pytest.mark.parametrize("sql", WRITES[:3] + WRITES[-4:] + ["UPDATE claim SET note = 'Y' WHERE id = 2",
                                                            "DELETE FROM claim WHERE id = 2"])
def test_a_filtered_update_or_delete_is_refused_on_any_other_engine(engine, sql):
    verdict = _decide(sql, engine, FILTERS[2] if engine == "duckdb" else FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "plain INSERT" in verdict.message


def test_a_with_the_caller_writes_before_the_write_is_refused_as_before():
    """The keyed write leads with a WITH of its own; one the caller writes there is refused, as on every write."""
    verdict = _decide("WITH x AS (SELECT 2 AS id) UPDATE claim SET note = 'Y' WHERE id IN (SELECT id FROM x)",
                      "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.UNSCOPED_CTE, verdict


def test_the_refusal_on_another_engine_says_only_what_it_takes():
    verdict = _decide("UPDATE claim SET note = 'Y' WHERE id = 2", "duckdb", FILTERS[0])
    assert isinstance(verdict, Refusal), verdict
    assert "rows cannot be changed on this source" in verdict.message, verdict.message
    assert "before the statement's own conditions" not in verdict.message, verdict.message


@pytest.mark.parametrize("sql", ["UPDATE claim SET note = 'Y' WHERE pg_catalog.upper(note) = 'X'",
                                 "UPDATE claim SET note = pg_catalog.upper(note) WHERE id = 2"])
def test_a_function_named_with_its_schema_is_refused_as_a_call(sql):
    verdict = _decide(sql, "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "call each function by its name alone" in verdict.message, verdict.message


@pytest.mark.parametrize(("sql", "called"), [
    ("UPDATE claim SET note = 'Y' WHERE pg_catalog.lower(note) = 'x'", "lower(note)"),
    ("UPDATE claim SET note = pg_catalog.btrim(note, ' ') WHERE id = 2", "btrim(note, ' ')"),
    ("DELETE FROM claim WHERE pg_catalog.length(note) > 0", "length(note)"),
])
def test_the_refusal_of_a_function_named_with_its_schema_shows_the_statements_own_call(sql, called):
    verdict = _decide(sql, "postgres", FILTERS[0])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert f"by its name alone, as {called}." in verdict.message, verdict.message
    assert "upper" not in verdict.message, verdict.message


def _gate(monkeypatch, dsn, switch):
    """What `server_dsn` does with `dsn` and `switch` as the environment's values (None: unset)."""
    for name, value in ((DSN_VARIABLE, dsn), (REQUIRED_VARIABLE, switch)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    try:
        return "returned", server_dsn()
    except pytest.skip.Exception as exc:
        return "skipped", str(exc)
    except pytest.fail.Exception as exc:
        return "failed", str(exc)


@pytest.mark.parametrize("dsn,switch,outcome", [
    (None, None, "skipped"), (None, "0", "skipped"), (None, "1", "failed"), (None, "true", "failed"),
    ("postgresql://x@127.0.0.1/postgres", "true", "failed"), ("postgresql://x@127.0.0.1/postgres", "1", "returned"),
])
def test_the_postgresql_cases_skip_only_where_the_switch_allows_it(monkeypatch, dsn, switch, outcome):
    """The CI job that runs this module sets the switch, so it cannot pass by skipping its PostgreSQL cases."""
    assert _gate(monkeypatch, dsn, switch)[0] == outcome


def test_the_ci_job_with_a_postgresql_server_runs_this_module_with_the_switch_set():
    """The step that runs the declared-key tests with the server and the switch (which that module checks it sets) runs
    this module and the write-parity module too, so their PostgreSQL cases run in CI and cannot pass by skipping."""
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "postgres-keys.yml"
    runs = [line.split() for line in workflow.read_text().splitlines() if line.lstrip().startswith("- run:")]
    step = [words for words in runs if "pytest" in words and "tests/test_pg_declared_keys.py" in words]
    assert len(step) == 1, step
    assert {f"tests/{Path(__file__).name}", "tests/test_write_rls_parity.py"} <= set(step[0]), step[0]


def test_a_plain_insert_into_a_filtered_duckdb_table_is_approved_and_runs_alike():
    verdict = _decide("INSERT INTO claim (id, region, amount, note, secret) VALUES (99, 'west', '5', 'N', 'S') "
                      "RETURNING id, note", "duckdb", FILTERS[2])
    assert isinstance(verdict, ApprovedWrite), verdict
    _alike(_Database("duckdb"), verdict.target_sql)


@pytest.mark.parametrize("sql", [
    "UPDATE claim SET note = s.note FROM sink s WHERE s.id = CAST(claim.amount AS INTEGER)",
    "DELETE FROM claim USING sink s WHERE s.id = CAST(claim.amount AS INTEGER)",
])
def test_a_filtered_write_joining_other_tables_is_refused(sql):
    verdict = _decide(sql, "postgres", FILTERS[1])
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "joins other tables to it" in verdict.message and "entitlement" not in verdict.message


@pytest.mark.parametrize("engine", ["duckdb", "postgres"])
def test_a_write_joining_other_tables_to_a_table_with_no_filter_is_approved(engine):
    policy = AccessPolicy(row_filters={"sink": "id > 0"}, policy_schema={t: set(c) for t, c in SCHEMA.items()})
    verdict = decide_write("UPDATE claim SET note = s.note FROM sink s WHERE s.id = claim.id", VISIBLE,
                           GrantSet(frozenset(VISIBLE), writable=frozenset(VISIBLE)), policy=policy, dialect=engine,
                           target=engine, writes_enabled=True)
    assert isinstance(verdict, ApprovedWrite), verdict


@pytest.mark.parametrize("name", ["mnemiq_fence", "mnemiq_keys"])
def test_a_statement_naming_a_table_like_the_filtered_copy_is_refused(name):
    visible = {**VISIBLE, name: {"id"}}
    policy = AccessPolicy(row_filters={"claim": FILTERS[1]}, policy_schema={**SCHEMA, name: {"id"}})
    verdict = decide_write(f"UPDATE claim SET note = 'Y' WHERE id IN (SELECT id FROM {name})", visible,
                           GrantSet(frozenset(visible), writable=frozenset(visible)), policy=policy,
                           dialect="postgres", writes_enabled=True)
    assert isinstance(verdict, Refusal) and verdict.code is RefusalCode.POLICY_TARGET_UNSUPPORTED, verdict
    assert "needs for itself" in verdict.message, verdict.message


def test_the_rows_of_a_partitioned_table_are_told_apart_by_their_partition():
    """A filtered UPDATE of a partitioned PostgreSQL table changes the visible row and never the hidden row that sits
    in the same place of another partition."""
    import psycopg

    with psycopg.connect(server_dsn(), autocommit=True) as con:
        con.execute("CREATE TEMPORARY TABLE claim (id INT, region VARCHAR, amount VARCHAR, note VARCHAR, "
                    "secret VARCHAR) PARTITION BY LIST (region)")
        con.execute("CREATE TEMPORARY TABLE claim_west PARTITION OF claim FOR VALUES IN ('west')")
        con.execute("CREATE TEMPORARY TABLE claim_east PARTITION OF claim FOR VALUES IN ('east')")
        con.execute("INSERT INTO claim VALUES (2, 'west', '10', 'ROW2-NOTE', 'ROW2-SECRET'), "
                    "(1, 'east', '20', 'ROW1-NOTE', 'ROW1-SECRET')")
        places = con.execute("SELECT ctid::text FROM claim ORDER BY id").fetchall()
        assert places[0] == places[1], places  # the hidden row and the visible one sit in the same place
        verdict = _decide("UPDATE claim SET note = 'Y' WHERE id > 0 RETURNING id", "postgres", "region = 'west'")
        assert isinstance(verdict, ApprovedWrite), verdict
        assert con.execute(verdict.target_sql).fetchall() == [(2,)]
        assert con.execute("SELECT id, note FROM claim ORDER BY id").fetchall() == [(1, "ROW1-NOTE"), (2, "Y")]


_COPY = ("WITH mnemiq_fence AS MATERIALIZED (SELECT tableoid AS mnemiq_row_oid, ctid AS mnemiq_row_key, id, note FROM "
         "claim WHERE mnemiq_row_filter_0123456789abcdef), mnemiq_keys AS MATERIALIZED (SELECT claim.mnemiq_row_oid, "
         "claim.mnemiq_row_key FROM mnemiq_fence AS claim WHERE claim.id = 2) UPDATE claim SET note = 'Y' WHERE "
         "(SELECT COUNT(*) FROM mnemiq_keys) >= 0 AND (claim.tableoid, claim.ctid) IN (SELECT "
         "mnemiq_keys.mnemiq_row_oid, mnemiq_keys.mnemiq_row_key FROM mnemiq_keys)")


@pytest.mark.parametrize("text,engine,accepted", [
    (_COPY, "postgres", True),
    (_COPY.replace(" MATERIALIZED", ""), "postgres", False),
    (_COPY.replace("ctid AS mnemiq_row_key", "id AS mnemiq_row_key"), "postgres", False),
    (_COPY.replace("mnemiq_fence", "other_copy"), "postgres", False),
    (_COPY, "duckdb", False),
    (_COPY.replace("mnemiq_keys AS MATERIALIZED", "mnemiq_keys AS"), "postgres", False),
    (_COPY.replace("WITH mnemiq_fence", "WITH RECURSIVE mnemiq_fence"), "postgres", False),
    (_COPY.replace(" UPDATE claim", ", extra AS MATERIALIZED (SELECT 1) UPDATE claim"), "postgres", False),
    (_COPY.replace("FROM mnemiq_fence AS claim WHERE claim.id = 2",
                   "FROM mnemiq_fence AS claim, claim AS other WHERE claim.id = 2"), "postgres", False),
    # the keys query reading a table of the copy's name in a schema or catalog, not the copy
    (_COPY.replace("FROM mnemiq_fence AS claim WHERE", "FROM public.mnemiq_fence AS claim WHERE"), "postgres", False),
    (_COPY.replace("FROM mnemiq_fence AS claim WHERE", "FROM db.public.mnemiq_fence AS claim WHERE"), "postgres",
     False),
    # both queries inside a subquery of the write's condition, not leading the write
    ("UPDATE claim SET note = 'Y' WHERE (claim.tableoid, claim.ctid) IN (WITH mnemiq_fence AS MATERIALIZED (SELECT "
     "tableoid AS mnemiq_row_oid, ctid AS mnemiq_row_key, id, note FROM claim WHERE "
     "mnemiq_row_filter_0123456789abcdef), mnemiq_keys AS MATERIALIZED (SELECT claim.mnemiq_row_oid, "
     "claim.mnemiq_row_key FROM mnemiq_fence AS claim WHERE claim.id = 2) SELECT mnemiq_keys.mnemiq_row_oid, "
     "mnemiq_keys.mnemiq_row_key FROM mnemiq_keys)", "postgres", False),
    # the copy inside a subquery of the write's condition, not leading the write
    ("UPDATE claim SET note = 'Y' WHERE (claim.tableoid, claim.ctid) IN (WITH mnemiq_fence AS MATERIALIZED (SELECT "
     "tableoid AS mnemiq_row_oid, ctid AS mnemiq_row_key, id, note FROM claim WHERE "
     "mnemiq_row_filter_0123456789abcdef) SELECT claim.mnemiq_row_oid, claim.mnemiq_row_key FROM mnemiq_fence AS "
     "claim WHERE claim.id = 2)", "postgres", False),
])
def test_the_text_that_runs_reads_the_table_only_through_the_filtered_copy(text, engine, accepted):
    """The check of the text that runs accepts the filtered copy's read of the table in its own shape only."""
    from mnemiq.sql.as_sent import outside_the_rewrite
    from mnemiq.sql.rls import Narrowing

    policy = AccessPolicy(row_filters={"claim": "id <> 1"}, policy_schema={"claim": {"id", "note"}})
    refused = outside_the_rewrite(text, engine, policy, [Narrowing(object="claim", rows=True, columns=False)])
    assert (refused is None) is accepted, refused


def test_the_one_argument_functions_are_listed():
    assert len(FUNCTIONS) > 100 and "ABS(amount)" in FUNCTIONS, FUNCTIONS[:5]
    assert sqlglot.parse_one(FUNCTIONS[0], read="postgres") is not None

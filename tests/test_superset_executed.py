"""`executed.check_executed`: mnemiq sends a statement to Superset only as Superset would run it, read from Superset's
own dry run, and `SupersetSqlAdapter` makes that dry run before every real `execute_sql`, on Oracle and on PostgreSQL.

What Superset would run is taken from rc2's own code: `tests/fixtures/superset_rc2_executed.json` was made by
`tests/fixtures/superset_rc2_executed.py` with Superset 7.0.0rc2 and its sqlglot, which the file records. The adapter's
tests drive it over a client that answers each tool as Superset and the extension would.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import sqlglot
from sqlglot import exp

from mnemiq.execute.runner import ExecutionError, SourceUnavailableError, run
from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.client import SupersetRefusedCaller, SupersetToolError, SupersetUnavailable
from mnemiq.superset.executed import (check_executed, check_tables_read, check_unruled, executed_sql,
                                      physical_reads, rule_key)
from mnemiq.superset.extension import TOOL_PREFIX, ExtensionMissing, ExtensionOutdated
from mnemiq.superset.names import RefusedStatement
from mnemiq.superset.payload import SupersetAccessRefused, SupersetQueryFailed
from tests.superset_fake import ruled_as_rc2, tables_read_as_mnemiq

RC2 = json.loads((Path(__file__).parent / "fixtures" / "superset_rc2_executed.json").read_text())
CASES = RC2["cases"]
TABLE_RULES = TOOL_PREFIX + "table_rules"
TABLES_READ = TOOL_PREFIX + "tables_read"


def _rules(case: dict, *, every: bool | None = None) -> dict[str, bool | None]:
    """The rules `check_executed` reads for a fixture's statement: whether a rule applies to each table it reads, as
    the case put rules on them (or `every` for all of them)."""
    ruled = set(case["ruled"])
    return {key: (name in ruled if every is None else every)
            for key, (_, _, name) in physical_reads(case["sent"], dialect="oracle").items()}


def _check(name: str, *, rules: dict | None = None, executed: str | None = None, limit: int | None = None) -> None:
    case = CASES[name]
    check_executed(case["sent"], case["executed"] if executed is None else executed,
                   rules=_rules(case) if rules is None else rules, dialect="oracle",
                   limit=case["limit"] if limit is None else limit)


def test_the_fixtures_were_made_by_superset_7_0_0rc2_and_its_sqlglot():
    """Remade with another Superset or sqlglot, the cases below say what changed."""
    assert (RC2["superset"], RC2["sqlglot"]) == ("7.0.0", "30.17.0")


@pytest.mark.parametrize("name", [
    "one table under its rule", "one table with no rule", "a join, one table ruled", "a CTE, a subquery and a schema",
    "a column qualified by its table's name", "a sampled table", "a table read twice", "a quoted table",
    "Superset's limit", "Superset's limit after an offset", "a subquery's own limit", "a statement's own limit",
    "the proof's probe", "the proof's probe selecting a constant",
])
def test_a_statement_superset_would_run_as_sent_passes(name):
    """rc2's own wrap of each table under its rule, and its limit in place of the statement's, read as the statement
    mnemiq sent."""
    _check(name)


def test_a_compared_is_not_null_as_mnemiq_prints_it_passes():
    """`(NOT x IS NULL) = 1`, as mnemiq prints a compared IS NOT NULL, rc2 renders as mnemiq reads it."""
    _check("IS NOT NULL compared, as mnemiq prints it")


# The cases whose statement mnemiq sends: held to rc2's rendering of it with a rule on every table it reads too.
SENDABLE = ["one table under its rule", "one table with no rule", "a join, one table ruled",
            "a CTE, a subquery and a schema", "a column qualified by its table's name", "a sampled table",
            "a table read twice", "a quoted table", "Superset's limit", "Superset's limit after an offset",
            "a subquery's own limit", "a statement's own limit", "the proof's probe",
            "the proof's probe selecting a constant", "IS NOT NULL compared, as mnemiq prints it",
            "a table read in a query and its subquery"]


def _everywhere(sent: str) -> dict[str, bool]:
    """Rules as if one applied to every table mnemiq reads in `sent`."""
    return dict.fromkeys(physical_reads(sent, dialect="oracle"), True)


@pytest.mark.parametrize("name", SENDABLE)
def test_rc2s_rendering_with_a_rule_on_every_table_wraps_each_place_a_table_is_read(name):
    """rc2's own `apply_rls` with the placeholder rule on every table it reads (`tables_read`'s `ruled`): every place
    mnemiq reads a table is wrapped, so `check_executed` with a rule on every table passes."""
    case = CASES[name]
    check_executed(case["sent"], case["placeholder"], rules=_everywhere(case["sent"]), dialect="oracle")


@pytest.mark.parametrize(("name", "kept"), [
    ("a table read twice", 'JOIN (\n  SELECT\n    *\n  FROM orders\n  WHERE\n    1 = 1\n) "B"'),
    ("a table read in a query and its subquery",
     'FROM (\n      SELECT\n        *\n      FROM orders\n      WHERE\n        1 = 1\n    ) "P"'),
])
def test_one_place_of_a_table_left_unwrapped_where_every_table_is_ruled_is_refused(name, kept):
    """A table read at two places, wrapped at one and not the other in the rendering with a rule on every table:
    refused, naming the table, whatever rules apply to the person asking."""
    case = CASES[name]
    assert kept in case["placeholder"]
    unwrapped = case["placeholder"].replace(kept, kept.split("(")[0] + 'orders "' + kept.rsplit('"', 2)[1] + '"')
    assert unwrapped != case["placeholder"]
    with pytest.raises(RefusedStatement, match="could not confirm for orders"):
        check_executed(case["sent"], unwrapped, rules=_everywhere(case["sent"]), dialect="oracle")


@pytest.mark.parametrize("name", [
    "CROSS APPLY", "OUTER APPLY", "TO_DATE with its NLS argument", "TO_TIMESTAMP with its NLS argument",
    "GROUP BY a column named sample", "IS NOT NULL compared", "a subquery's outer-join mark",
])
def test_a_statement_superset_would_render_otherwise_is_refused(name):
    """rc2 renders each of these otherwise than mnemiq reads it: APPLY as a JOIN LATERAL, an NLS argument dropped, a
    column named sample read as a SAMPLE clause, `X IS NOT NULL = 1` as `NOT X IS NULL = 1`, a subquery's `(+)`
    dropped (mnemiq reads it, and prints the subquery without it)."""
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _check(name)


def test_the_refusal_quotes_where_the_statement_was_read_otherwise():
    with pytest.raises(RefusedStatement) as refused:
        _check("TO_DATE with its NLS argument")
    assert "TO_DATE('01-JAN-2024', 'DD-MON-YYYY', 'NLS_DATE_LANGUAGE = AMERICAN')" in str(refused.value)
    assert "write that part of it another way" in str(refused.value)


def test_a_qualifier_two_tables_share_is_refused():
    """`SELECT ORDERS.ID FROM SHOP.ORDERS, ORDERS`: mnemiq refuses a statement whose qualifier, in the SQL Superset
    would run, names no one source of its query, with a rule on the tables or without."""
    for name in ("a qualifier two tables share", "a qualifier two tables share, no rule"):
        with pytest.raises(RefusedStatement, match=r"ORDERS\.ID"):
            _check(name)


def test_a_qualifier_naming_another_source_in_what_superset_would_run_is_refused():
    """mnemiq refuses a statement whose qualifier would resolve to another source in the SQL Superset would run than
    in the statement sent: `t.x` names the subquery's `t` as sent, and the outer `"T"` in what Superset would run."""
    with pytest.raises(RefusedStatement, match=r"t\.x"):
        _check("a qualifier that would name an outer table")


def test_a_bare_occurrence_of_a_ruled_table_is_refused():
    """A table a rule applies to, bare in the statement Superset would run, is refused."""
    bare = CASES["one table with no rule"]["executed"]
    with pytest.raises(RefusedStatement, match="orders"):
        _check("one table under its rule", executed=bare)


@pytest.mark.parametrize("told", [None, "absent"], ids=["cannot tell", "not asked"])
def test_a_bare_table_mnemiq_cannot_tell_the_rules_of_is_refused(told):
    """A table whose rules mnemiq cannot tell, or did not ask about, must be wrapped too."""
    with pytest.raises(RefusedStatement, match="orders"):
        _check("one table with no rule", rules={} if told == "absent" else {"orders": None})


def test_a_table_wrapped_with_no_rule_said_passes():
    """A table Superset wraps though `table_rules` said no rule applies is read under a rule, never more rows."""
    _check("one table under its rule", rules={"orders": False})


def test_one_occurrence_bare_of_a_table_read_twice_is_refused():
    """Every occurrence of a ruled table is wrapped, not only one."""
    executed = CASES["a table read twice"]["executed"]
    once = executed.replace('JOIN (\n  SELECT\n    *\n  FROM orders\n  WHERE\n    region = \'west\'\n) "B"',
                            'JOIN orders "B"')
    assert once != executed
    with pytest.raises(RefusedStatement, match="orders"):
        _check("a table read twice", executed=once)


@pytest.mark.parametrize(("old", "new"), [
    ("FROM orders\n  WHERE", "FROM customers\n  WHERE"),
    (') "O"', ') "C"'),
    ("SELECT\n    *\n  FROM orders", "SELECT\n    id\n  FROM orders"),
], ids=["another table", "another alias", "not every column"])
def test_a_wrap_that_is_not_rc2s_wrap_of_the_table_is_refused(old, new):
    executed = CASES["one table under its rule"]["executed"]
    assert old in executed
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _check("one table under its rule", executed=executed.replace(old, new))


def test_a_cte_reference_superset_wraps_is_refused():
    """Only a table mnemiq reads may stand under a wrap: a CTE's reference wrapped is not the statement mnemiq read."""
    case = CASES["a CTE, a subquery and a schema"]
    executed = case["executed"].replace("FROM recent r", "FROM (SELECT * FROM recent WHERE region = 'west') r")
    assert executed != case["executed"]
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _check("a CTE, a subquery and a schema", executed=executed)


def test_an_executed_statement_that_reads_differently_is_refused():
    executed = CASES["one table under its rule"]["executed"].replace("'open'", "'shut'")
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _check("one table under its rule", executed=executed)


def test_an_executed_statement_selecting_fewer_columns_is_refused():
    executed = CASES["one table under its rule"]["executed"]
    assert "o.id,\n  o.status" in executed
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _check("one table under its rule", executed=executed.replace("o.id,\n  o.status", "o.id"))


def test_only_the_top_level_limit_is_excepted():
    """A subquery's own row limit is the statement's, where a limit is asked or not."""
    executed = CASES["a subquery's own limit"]["executed"]
    assert "FETCH FIRST 5 ROWS ONLY" in executed
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _check("a subquery's own limit", executed=executed.replace("FETCH FIRST 5 ROWS", "FETCH FIRST 50 ROWS"))


def test_supersets_limit_where_none_was_asked_is_refused():
    """The limit is excepted only where the call asked Superset for one."""
    case = CASES["Superset's limit"]
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        check_executed(case["sent"], case["executed"], rules=_rules(case), dialect="oracle", limit=None)


@pytest.mark.parametrize("asked", [6, None], ids=["fewer asked", "a limit of no count"])
def test_supersets_limit_must_be_at_most_the_rows_asked(asked):
    case = CASES["Superset's limit"]
    executed = case["executed"] if asked else case["executed"].replace("FETCH FIRST 7 ROWS ONLY",
                                                                       "FETCH FIRST 7 PERCENT ROWS ONLY")
    with pytest.raises(RefusedStatement, match="row limit"):
        check_executed(case["sent"], executed, rules=_rules(case), dialect="oracle", limit=asked or 7)


@pytest.mark.parametrize("executed", ["SELECT o.id FROM orders \"O\"; SELECT 1 FROM dual", "SELEC nothing FROM ("],
                         ids=["two statements", "unreadable"])
def test_an_executed_text_mnemiq_cannot_read_as_one_statement_is_refused(executed):
    with pytest.raises(RefusedStatement):
        _check("one table with no rule", executed=executed)


@pytest.mark.parametrize("text", ["EXPLAIN PLAN FOR SELECT * FROM secret", "CALL p()", "SHOW TABLES",
                                  "SELECT 1 FROM dual UNION ALL (EXPLAIN PLAN FOR SELECT 1 FROM dual)",
                                  'SELECT o.id FROM shop..orders "O"'])
def test_only_a_query_is_checked_on_either_side(text):
    """A text mnemiq's parser reads as no query, or holding a command it does not model, is unreadable sent or run:
    it reads no table for mnemiq, so nothing about it could be confirmed."""
    query = CASES["one table with no rule"]
    with pytest.raises(RefusedStatement, match="could not read"):
        check_executed(text, text, rules={}, dialect="oracle")
    with pytest.raises(RefusedStatement, match="mnemiq could not read the statement"):
        check_executed(text, query["executed"], rules={}, dialect="oracle")
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        check_executed(query["sent"], text, rules={"orders": False}, dialect="oracle")
    with pytest.raises(RefusedStatement, match="mnemiq could not read the statement"):
        physical_reads(text, dialect="oracle")


def test_a_sent_text_mnemiq_cannot_read_as_one_statement_is_refused():
    with pytest.raises(RefusedStatement, match="mnemiq could not read the statement as one query"):
        check_executed("SELEC nothing FROM (", CASES["one table with no rule"]["executed"], rules={}, dialect="oracle")


def test_a_dry_runs_one_executed_statement_is_read():
    payload = {"success": True, "statements": [{"original_sql": "x", "executed_sql": "SELECT 1 FROM dual"}]}
    assert executed_sql(payload) == "SELECT 1 FROM dual"


@pytest.mark.parametrize("statements", [None, [], "SELECT 1", [{"original_sql": "x"}], [{"executed_sql": 7}],
                                        [{"executed_sql": "SELECT 1 FROM dual"}] * 2])
def test_a_dry_run_without_exactly_one_executed_statement_is_refused(statements):
    with pytest.raises(RefusedStatement, match="dry run"):
        executed_sql({"success": True, "statements": statements})


def test_the_tables_read_are_keyed_as_supersets_rule_lookup_names_them():
    """Each table mnemiq reads, by the parts the statement names it with, a CTE's reference left out."""
    read = physical_reads(CASES["a CTE, a subquery and a schema"]["sent"], dialect="oracle")
    assert read == {"shop.orders": ("", "shop", "orders"), "lines": ("", "", "lines")}
    assert rule_key("", "", "OrderItems") == "OrderItems"
    assert rule_key("", "a.b", "c") == "a%2Eb.c"


# ---------------------------------------------------------------- the tables Superset's access check reads

SENT = 'SELECT o.id FROM orders "O" JOIN shop2.lines "L" ON l.order_id = o.id'


def _read(*tables) -> frozenset:
    return frozenset(tables)


def test_every_table_mnemiq_reads_must_be_one_superset_reads():
    """Each table mnemiq reads, by the schema that qualifies it or the session's, must be among the tables Superset's
    access check reads (the extension's `tables_read`), and each of those one mnemiq reads: a table only Superset reads
    is refused, naming it. The catalog Superset qualifies an unqualified table by is the database's own."""
    both = _read(("live", "shop", "orders"), ("live", "shop2", "lines"))
    check_tables_read(SENT, both, schema="shop", dialect="oracle")
    with pytest.raises(RefusedStatement, match="Superset reads shop.extra in it, which mnemiq does not read"):
        check_tables_read(SENT, both | {("live", "shop", "extra")}, schema="shop", dialect="oracle")
    check_tables_read(SENT, _read((None, "shop", "orders"), (None, "shop2", "lines")), schema="shop", dialect="oracle")
    check_tables_read('WITH r AS (SELECT o.id FROM orders "O") SELECT r.id FROM r', _read((None, "shop", "orders")),
                      schema="shop", dialect="oracle")


@pytest.mark.parametrize(("read", "named"), [
    (_read(("live", "shop", "orders")), "shop2.lines"),
    (_read(("live", "shop", "orders"), ("live", "shop", "lines")), "shop2.lines"),
    (_read(("live", "shop2", "orders"), ("live", "shop2", "lines")), "orders"),
    (_read(("live", "shop", "ORDERS"), ("live", "shop2", "lines")), "orders"),
], ids=["left out", "in another schema", "unqualified, in another schema", "in another case"])
def test_a_table_mnemiq_reads_and_superset_does_not_is_refused(read, named):
    with pytest.raises(RefusedStatement, match=f"which mnemiq could not confirm for {re.escape(named)}, so it was not"):
        check_tables_read(SENT, read, schema="shop", dialect="oracle")


def test_a_table_named_by_a_catalog_is_compared_by_it():
    sent = 'SELECT o.id FROM cat1.shop.orders "O"'
    check_tables_read(sent, _read(("cat1", "shop", "orders")), schema="shop", dialect="oracle")
    with pytest.raises(RefusedStatement, match="could not confirm"):
        check_tables_read(sent, _read(("cat2", "shop", "orders")), schema="shop", dialect="oracle")


def test_tables_superset_reads_that_mnemiq_cannot_tell_is_a_refusal():
    with pytest.raises(RefusedStatement, match="could not tell which tables Superset reads"):
        check_tables_read(SENT, None, schema="shop", dialect="oracle")


# ---------------------------------------------------------------- the adapter


ROWS = {"success": True, "rows": [{"id": 1}], "columns": [{"name": "id", "type": "int64"}], "row_count": 1}


class _Superset:
    """Stands in for `SupersetMcp` before Superset and the extension: records each call; answers a dry run with the
    statement it is given as `executed` (by default, a statement whose text Superset would run as sent), `tables_read`
    with `read` (by default, the tables mnemiq reads in the statement, in the schema asked where it names none),
    `table_rules` from `rules` by table name (`answers` in its place when given), and a run with one row. Its default
    `tables_read` answer renders every one of those tables wrapped (`superset_fake.ruled_as_rc2`)."""

    def __init__(self, *, executed=None, rules: dict | None = None, answers=None, read=None, run=ROWS) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.executed, self.rules, self.answers, self.read, self.run = executed, rules or {}, answers, read, run

    def call(self, tool: str, request: dict, *, timeout_s: float | None = None) -> dict:
        self.calls.append((tool, request))
        if tool == "execute_sql" and request.get("dry_run"):
            executed = self.executed(request["sql"]) if callable(self.executed) else self.executed
            if isinstance(executed, (Exception, dict)):
                if isinstance(executed, Exception):
                    raise executed
                return executed
            return {"success": True, "rows": None, "columns": None,
                    "statements": [{"original_sql": request["sql"], "executed_sql": executed or request["sql"],
                                    "row_count": 0, "data": None}]}
        if tool == "execute_sql":
            return self.run
        if tool == TABLES_READ:
            if "sql" not in request:
                return {"refused": "request", "field": "sql"}  # the extension's answer to its probe
            answer = self.read(request) if callable(self.read) else self.read
            if isinstance(answer, Exception):
                raise answer
            if answer is not None:
                return answer
            return tables_read_as_mnemiq(request)
        if tool == TABLE_RULES:
            if "tables" not in request and not callable(self.answers):
                return {"refused": "the request names no tables"}  # the extension's answer to its probe
            if self.answers is not None:
                answer = self.answers(request) if callable(self.answers) else self.answers
                if isinstance(answer, Exception):
                    raise answer
                return answer
            return {"tables": [{"table": name, "applies": self.rules.get(name, False)} for name in request["tables"]]}
        raise AssertionError(f"unexpected call of {tool}")


def fence(sql: str, *, dialect: str) -> str:
    """`fence.fence`, imported when called: `sql` with every table it reads fenced."""
    from mnemiq.superset.fence import fence as fenced

    return fenced(sql, dialect=dialect)


def _oracle(superset: _Superset, **kwargs) -> SupersetSqlAdapter:
    return SupersetSqlAdapter(superset, database_id=7, schema="shop", dialect="oracle", **kwargs)


def _tools(superset: _Superset) -> list[str]:
    return [tool if not request.get("dry_run") else "dry run" for tool, request in superset.calls]


def test_on_oracle_table_rules_comes_first_then_tables_read_the_dry_run_and_the_real_call(superset_oracle):
    """`table_rules` for the tables the statement reads first, which says where it is fenced (`fence`); then
    `tables_read` of the statement as sent, its answer checked, then the dry run, held to the same `table_rules` answer,
    then the real call, which carries the dry run's options but `dry_run`."""
    case = CASES["one table under its rule"]
    sent = fence(case["sent"], dialect="oracle")
    superset = _Superset(executed=ruled_as_rc2, rules={"orders": True})
    table = _oracle(superset).execute_arrow(case["sent"])
    assert table.num_rows == 1
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run", "execute_sql"]
    (_, asked), (_, read), (_, probe), (_, real) = superset.calls
    assert probe == {**real, "dry_run": True} and "dry_run" not in real
    assert real == {"database_id": 7, "sql": sent, "schema": "shop", "timeout": 30}
    assert read == {"database_id": 7, "schema": "shop", "sql": sent}
    assert asked == {"database_id": 7, "schema": "shop", "tables": ["orders"]}


def test_on_oracle_a_refused_statement_is_never_run(superset_oracle):
    """A bare occurrence of a ruled table: the check refuses it, as a statement for the model to repair, and the
    real call is never made."""
    case = CASES["one table under its rule"]
    superset = _Superset(executed=lambda sql: sql, rules={"orders": True})
    with pytest.raises(SupersetQueryFailed, match="orders"):
        _oracle(superset).execute_arrow(case["sent"])
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run"]


def test_on_oracle_supersets_own_refusal_of_the_dry_run_is_raised_as_from_a_run(superset_oracle):
    refused = {"success": False, "error": "You need access to the following tables: `shop.secret`",
               "error_type": "TABLE_SECURITY_ACCESS_ERROR"}
    superset = _Superset(executed=refused)
    with pytest.raises(Exception) as raised:
        _oracle(superset).execute_arrow('SELECT s.id FROM secret "S"')
    assert type(raised.value) is SupersetAccessRefused, raised.value
    # The failure asks `table_rules` afresh for the table the request was told no rule applies to, before its text is
    # chosen (`_ruled_now`).
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run", TABLE_RULES]


def test_on_oracle_the_limit_and_refresh_the_real_call_carries_are_the_dry_runs(superset_oracle):
    """A statement asked again below its limit, by an adapter that refreshes every statement: the dry run carries that
    limit and that refresh, so Superset transforms the statement it then runs the same way, and the check excepts
    the limit Superset puts in place."""
    case = CASES["Superset's limit"]
    superset = _Superset(executed=case["executed"], rules={"orders": False})
    _oracle(superset, refresh_every_statement=True)._execute_sql(case["sent"], None, row_limit=7)
    _, _, (_, probe), (_, real) = superset.calls
    assert probe == {**real, "dry_run": True} and real["limit"] == 7 and real["force_refresh"] is True


def test_on_oracle_a_dry_run_asked_for_is_the_check_s_own(superset_oracle):
    """`dry_run` sends one dry run, checked, and no real call."""
    superset = _Superset()
    _oracle(superset).dry_run('SELECT o.id FROM orders "O"')
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run"]


def test_on_oracle_the_proofs_probe_is_checked_too(superset_oracle):
    case = CASES["the proof's probe"]
    superset = _Superset(executed=ruled_as_rc2, rules={"orders": True})
    adapter = _oracle(superset)
    superset.run = {"success": True, "rows": [], "columns": [{"name": "region", "type": "object"},
                                                             {"name": "n", "type": "int64"}]}
    adapter.validate('SELECT o.region, COUNT(*) AS n FROM orders "O" GROUP BY o.region')
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run", "execute_sql"]
    assert superset.calls[2][1]["sql"] == fence(case["sent"], dialect="oracle")


def test_on_oracle_tables_are_asked_by_the_schema_that_qualifies_them(superset_oracle):
    """One `table_rules` call per schema: a table the statement qualifies, in its schema; an unqualified one, in the
    session's."""
    superset = _Superset()
    _oracle(superset).execute_arrow('SELECT o.id FROM shop2.orders "O" JOIN lines "L" ON l.order_id = o.id '
                                    'JOIN shop2.items "I" ON i.id = l.item_id')
    asked = [request for tool, request in superset.calls if tool == TABLE_RULES]
    assert asked == [{"database_id": 7, "schema": "shop2", "tables": ["orders", "items"]},
                     {"database_id": 7, "schema": "shop", "tables": ["lines"]}]


def test_on_oracle_a_rule_superset_cannot_tell_of_is_one_the_table_must_be_wrapped_for(superset_oracle):
    """`table_rules` that cannot tell (a malformed answer) of an extension that offers it: the table must be wrapped,
    and bare it is refused."""
    superset = _Superset(answers={"tables": "not a list"})
    with pytest.raises(SupersetQueryFailed, match="could not tell whether one applies to orders"):
        _oracle(superset).execute_arrow('SELECT o.id FROM orders "O"')
    assert _tools(superset) == [TABLE_RULES, TABLE_RULES, TABLES_READ, "dry run"]


@pytest.mark.parametrize(("missing", "raised"), [("all", ExtensionMissing), ("table_rules", ExtensionOutdated)])
def test_on_oracle_superset_without_table_rules_ends_the_request(superset_oracle, missing, raised):
    """Without the extension's `table_rules` (no extension, or one older than 0.3.0) nothing is sent: the adapter
    raises the extension's refusal, remembered as the request's end, and the runner reads it as a source that did
    not answer rather than a statement to repair."""
    masked = SupersetToolError("Error: Internal error in extensions.agenticfabriq.mnemiq.table_rules: An unexpected "
                               "error occurred. Error ID: x.",
                               detail="Error: Internal error in extensions.agenticfabriq.mnemiq.table_rules: An "
                                      "unexpected error occurred. Error ID: x.")

    def answers(request):
        return masked

    class _Without(_Superset):
        def call(self, tool, request, *, timeout_s=None):
            if tool == TOOL_PREFIX + "dataset_metrics":
                self.calls.append((tool, request))
                if missing == "all":
                    raise SupersetToolError("masked", detail="Error: Internal error in extensions.agenticfabriq."
                                                             "mnemiq.dataset_metrics: An unexpected error occurred.")
                return {"datasets": []}
            return super().call(tool, request, timeout_s=timeout_s)

    superset = _Without(answers=answers)
    adapter = _oracle(superset)
    with pytest.raises(raised):
        adapter.execute_arrow('SELECT o.id FROM orders "O"')
    assert isinstance(adapter.terminal_refusal, raised)
    assert "execute_sql" not in [tool for tool, request in superset.calls if not request.get("dry_run")]
    with pytest.raises(ExecutionError) as ended:
        run(_oracle(_Without(answers=answers)), 'SELECT o.id FROM orders "O"')
    assert isinstance(ended.value, SourceUnavailableError), ended.value


def test_on_oracle_a_refusal_of_the_caller_at_table_rules_is_remembered(superset_oracle):
    refused = SupersetRefusedCaller("refused")
    superset = _Superset(answers=lambda request: refused)
    adapter = _oracle(superset)
    with pytest.raises(SupersetRefusedCaller):
        adapter.execute_arrow('SELECT o.id FROM orders "O"')
    assert adapter.terminal_refusal is refused


def test_on_oracle_a_table_superset_does_not_read_as_mnemiq_does_is_never_sent(superset_oracle):
    """`tables_read` without a table mnemiq reads: nothing is sent, not even the dry run, the reason naming the
    table."""
    superset = _Superset(read={"tables": [{"catalog": None, "schema": "shop", "table": "orders"}],
                               "ruled": 'SELECT o.id FROM orders "O"'})
    with pytest.raises(SupersetQueryFailed, match="could not confirm for lines"):
        _oracle(superset).execute_arrow('SELECT o.id FROM orders "O" JOIN lines "L" ON l.order_id = o.id')
    assert _tools(superset) == [TABLE_RULES, TABLES_READ]


def test_on_oracle_a_place_superset_would_not_wrap_under_a_rule_on_every_table_is_never_sent(superset_oracle):
    """`tables_read`'s rendering with a rule on every table leaves one place a table is read unwrapped: nothing is
    sent, not even the dry run, the reason naming the table."""
    case = CASES["a table read twice"]
    unwrapped = case["placeholder"].replace('JOIN (\n  SELECT\n    *\n  FROM orders\n  WHERE\n    1 = 1\n) "B"',
                                            'JOIN orders "B"')

    def read(request):
        return {**tables_read_as_mnemiq(request), "ruled": unwrapped}

    superset = _Superset(executed=case["executed"], read=read)
    with pytest.raises(SupersetQueryFailed, match="could not confirm for orders"):
        _oracle(superset).execute_arrow(case["sent"])
    assert _tools(superset) == [TABLE_RULES, TABLES_READ]


@pytest.mark.parametrize("door", ["ask", "made dataset"])
def test_on_oracle_a_text_superset_would_read_as_a_template_never_reaches_execute_sql(superset_oracle, door):
    """On Oracle, `tables_read` answers unreadable a text its database's template processor would not read as plain
    text (here a comment holding the processor's own delimiters), and nothing reaches `execute_sql`, neither the dry
    run nor the real call, so Superset never renders it."""
    sent = 'SELECT o.id FROM orders "O" /* << side_effect() >> */'

    def read(request):
        return {"unreadable": True} if "<<" in request["sql"] else tables_read_as_mnemiq(request)

    superset = _Superset(read=read)
    with pytest.raises(SupersetQueryFailed if door == "ask" else RefusedStatement,
                       match="could not tell which tables Superset reads"):
        if door == "ask":
            _oracle(superset).execute_arrow(sent)
        else:
            _oracle(superset).confirm_sent(sent)
    assert "execute_sql" not in [tool for tool, _ in superset.calls], superset.calls
    # The answer, and the probe telling it from an old extension; asked, a statement's `table_rules` comes first.
    assert [tool for tool in _tools(superset) if tool != TABLE_RULES] == [TABLES_READ, TABLES_READ]


def test_on_oracle_confirm_sent_asks_tables_read_before_its_dry_run(superset_oracle):
    case = CASES["one table under its rule"]
    superset = _Superset(executed=case["executed"], rules={"orders": True})
    _oracle(superset).confirm_sent(case["sent"])
    assert _tools(superset) == [TABLES_READ, "dry run", TABLE_RULES]


def test_on_oracle_tables_read_that_cannot_tell_is_a_refusal(superset_oracle):
    """An answer mnemiq cannot read (here a text Superset says it cannot read) from an extension that offers the tool:
    refused, for the model to repair, after the probe that tells it from an older extension."""
    superset = _Superset(read={"unreadable": True})
    with pytest.raises(SupersetQueryFailed, match="could not tell which tables Superset reads"):
        _oracle(superset).execute_arrow('SELECT o.id FROM orders "O"')
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, TABLES_READ]


@pytest.mark.parametrize("at", [TABLES_READ, TABLE_RULES])
def test_on_oracle_superset_not_answering_the_check_is_superset_unavailable(superset_oracle, at):
    """Superset not answering `tables_read` or `table_rules` is no answer mnemiq cannot read: the adapter raises it as
    Superset not answering, the runner ends the turn on it rather than repair the statement, and nothing is sent. The
    extension's probe is answered here, as Superset answers a call after one it did not."""
    silent = SupersetUnavailable("Superset did not answer")

    def rules(request):
        return silent if "tables" in request else {"refused": "request", "field": "tables"}

    superset = _Superset(read=silent if at == TABLES_READ else None, answers=rules if at == TABLE_RULES else None)
    with pytest.raises(SupersetUnavailable):
        _oracle(superset).execute_arrow('SELECT o.id FROM orders "O"')
    assert "execute_sql" not in [tool for tool, request in superset.calls if not request.get("dry_run")]
    with pytest.raises(ExecutionError) as ended:
        run(_oracle(superset), 'SELECT o.id FROM orders "O"')
    assert isinstance(ended.value, SourceUnavailableError), ended.value


# ---------------------------------------------------------------- PostgreSQL

PG = RC2["postgres"]
PG_CASES = PG["cases"]


def _pg_rules(case: dict, *, every: bool | None = None) -> dict[str, bool | None]:
    """`_rules` for a PostgreSQL case: whether a rule applies to each table mnemiq reads in it, as the case put rules on
    the tables rc2 reads (or `every` for all of them)."""
    ruled = set(case["ruled"])
    return {key: (name in ruled if every is None else every)
            for key, (_, _, name) in physical_reads(case["sent"], dialect="postgres").items()}


def _pg_read(case: dict) -> frozenset:
    """The tables rc2 reads in a PostgreSQL case, as the extension's `tables_read` answers them."""
    return frozenset(tuple(table) for table in case["tables"])


# rc2's own answers for a statement calling a built-in by a quoted name, which mnemiq does not send
# (`test_a_built_in_called_by_a_quoted_name_is_refused_with_rc2s_answers`).
PG_QUOTED_CALLS = ["a built-in called by a quoted lower-case name", "a built-in called by a quoted upper-case name",
                   "CEIL called by a quoted name", "CEIL called by a quoted name in a function in FROM",
                   "COALESCE called by a quoted name"]
# rc2's own answers for a statement naming a built-in type by a quoted name where it casts, which mnemiq does not send
# either (`test_a_built_in_type_named_by_a_quoted_name_is_refused_with_rc2s_answers`).
PG_QUOTED_TYPES = ["a built-in type named by a quoted name in a cast",
                   "a built-in type named by a quoted name after ::"]


@pytest.mark.parametrize("name", [name for name in PG_CASES if name not in PG_QUOTED_CALLS + PG_QUOTED_TYPES])
def test_on_postgres_a_statement_superset_would_run_as_sent_passes(name):
    """Each statement rc2 reads as mnemiq does, PostgreSQL's own syntax among them: every table mnemiq reads is among
    the tables rc2's access check reads, rc2's rendering with a rule on every table wraps each place it is read, and
    rc2's dry run with the case's rules (and the limit asked) reads as the statement sent."""
    case = PG_CASES[name]
    check_tables_read(case["sent"], _pg_read(case), schema=PG["schema"], dialect="postgres")
    check_executed(case["sent"], case["placeholder"], rules=_pg_rules(case, every=True), dialect="postgres")
    check_executed(case["sent"], case["executed"], rules=_pg_rules(case), dialect="postgres", limit=case["limit"])


# Superset's answers made up for the tests below, not rc2's: Superset reading a statement apart from mnemiq, each way.
# The statement of a case of `PG_CASES`, as the adapter sends it for a person under a rule on `orders`, and for one
# under none; and the tables `tables_read` answers for the statement it is given, each in `PG`'s catalog and schema.
PG_FENCED = PG_CASES["a fenced table under its rule"]["sent"]
PG_UNFENCED = PG_CASES["one table under its rule"]["sent"]
PG_JOIN = PG_CASES["a join, one table ruled"]["sent"]
PG_WITH = PG_CASES["a CTE over a fenced table"]


def _answered(*tables: str, ruled: str) -> dict:
    """A `tables_read` answer: `tables`, and `ruled` as the rendering with a rule on every one of them."""
    return {"tables": [{"catalog": PG["catalog"], "schema": PG["schema"], "table": table} for table in tables],
            "ruled": ruled}


def _orders_left_out(sql: str) -> dict:
    """Superset reading every table mnemiq reads in `sql` but `orders`, and rendering no wrap at `orders`."""
    if "customers" in sql:
        return _answered("customers", ruled=sql.replace("customers AS c", "(SELECT * FROM customers WHERE 1 = 1) AS c"))
    return _answered(ruled=sql)


def _wrapping_a_cte_read(sql: str, rule: str = "1 = 1") -> str:
    """`sql`, which reads `orders` in its CTE `recent`, rendered with a rule on `orders` and on the read of `recent`
    too, a source mnemiq takes for no table."""
    sql = sql.replace("FROM orders OFFSET 0", f'FROM (SELECT * FROM orders WHERE {rule}) AS "orders" OFFSET 0')
    sql = sql.replace("FROM orders AS o", f"FROM (SELECT * FROM orders WHERE {rule}) AS o")
    return sql.replace("FROM recent AS r", f"FROM (SELECT * FROM recent WHERE {rule}) AS r")


@pytest.mark.parametrize("sent", [PG_FENCED, PG_UNFENCED, PG_JOIN])
def test_on_postgres_a_table_mnemiq_reads_and_superset_does_not_is_refused(sent):
    """Superset's reading holds no `orders` where mnemiq reads it, and its rendering with a rule on every table it
    reads puts none there. Refused by the tables Superset reads, naming the table, and by that rendering, as by a dry
    run that carries no rule on `orders`."""
    answer = _orders_left_out(sent)
    with pytest.raises(RefusedStatement, match=r'only when Superset reads each table mnemiq reads in it, which mnemiq '
                                               r'could not confirm for orders'):
        check_tables_read(sent, frozenset(tuple(t.values()) for t in answer["tables"]), schema=PG["schema"],
                          dialect="postgres")
    rules = dict.fromkeys(physical_reads(sent, dialect="postgres"), True)
    with pytest.raises(RefusedStatement, match=r"would apply each row rule .* could not confirm for orders"):
        check_executed(sent, answer["ruled"], rules=rules, dialect="postgres")


@pytest.mark.parametrize("sent", [PG_WITH["sent"], PG_WITH["sent"].replace("(SELECT * FROM orders OFFSET 0)", "orders")])
def test_on_postgres_a_wrap_where_mnemiq_reads_no_table_is_refused(sent):
    """Superset's rendering with a rule on every table it reads wraps the read of the statement's CTE too, where mnemiq
    reads no table. Where Superset's reading names it among its tables, refused by that reading (one table more than
    mnemiq reads); where it names only the table mnemiq reads, by that rendering, as by a dry run that puts a rule
    there."""
    named = (PG["catalog"], PG["schema"], "recent")
    with pytest.raises(RefusedStatement, match="Superset reads public.recent in it, which mnemiq does not read"):
        check_tables_read(sent, frozenset({(PG["catalog"], PG["schema"], "orders"), named}), schema=PG["schema"],
                          dialect="postgres")
    check_tables_read(sent, frozenset({(PG["catalog"], PG["schema"], "orders")}), schema=PG["schema"],
                      dialect="postgres")
    rules = dict.fromkeys(physical_reads(sent, dialect="postgres"), True)
    for executed in (_wrapping_a_cte_read(sent), _wrapping_a_cte_read(sent, "region = 'west'")):
        with pytest.raises(RefusedStatement, match=r'Superset would run a different statement from this one: it reads '
                                                   r'recent AS r otherwise than mnemiq does'):
            check_executed(sent, executed, rules=rules, dialect="postgres")


def _pg_superset(**kwargs) -> _Superset:
    """`_Superset` on PostgreSQL, whose `tables_read` and dry run answer each statement of `PG_CASES` as rc2 does: its
    tables and its rendering with a rule on every one, and its rendering under the case's rules; a statement no case
    holds is a test's mistake."""
    by_sent = {case["sent"]: case for case in PG_CASES.values()}

    def read(request):
        case = by_sent[request["sql"]]
        return {"tables": [{"catalog": catalog, "schema": schema, "table": table}
                           for catalog, schema, table in case["tables"]], "ruled": case["placeholder"]}

    def executed(sql):
        return by_sent[sql]["executed"]

    return _Superset(read=read, executed=executed, **kwargs)


def _postgres(superset: _Superset) -> SupersetSqlAdapter:
    return SupersetSqlAdapter(superset, database_id=7, schema=PG["schema"], dialect="postgres")


def test_on_postgres_table_rules_comes_first_then_tables_read_the_dry_run_and_the_real_call():
    """As on Oracle: `table_rules` for the tables the statement reads, which says where it is fenced; then `tables_read`
    of the statement as sent, its answer checked, then the dry run, held to the same `table_rules` answer, then the real
    call, which carries the dry run's options but `dry_run`."""
    case = PG_CASES["a fenced table under its rule"]
    superset = _pg_superset(rules={"orders": True})
    table = _postgres(superset).execute_arrow("SELECT o.id FROM orders AS o WHERE o.status = 'open'")
    assert table.num_rows == 1
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run", "execute_sql"]
    (_, asked), (_, read), (_, probe), (_, real) = superset.calls
    assert probe == {**real, "dry_run": True} and "dry_run" not in real
    assert real == {"database_id": 7, "sql": case["sent"], "schema": "public", "timeout": 30}
    assert read == {"database_id": 7, "schema": "public", "sql": case["sent"]}
    assert asked == {"database_id": 7, "schema": "public", "tables": ["orders"]}


@pytest.mark.parametrize("ruled", [True, False])
@pytest.mark.parametrize("asked", ["SELECT o.id FROM orders AS o WHERE o.status = 'open'",
                                   "SELECT o.id, c.name FROM orders AS o JOIN customers AS c ON c.id = o.customer_id"])
def test_on_postgres_a_table_superset_does_not_read_is_never_sent(asked, ruled):
    """Superset's own reading of the statement holds no `orders`, which mnemiq reads, for a person under a rule on it
    and for one under none: nothing is sent, not the dry run, nor the statement. Refused for the model to repair, naming
    the table."""
    superset = _Superset(rules={"orders": ruled}, read=lambda request: _orders_left_out(request["sql"]))
    with pytest.raises(SupersetQueryFailed, match=r'only when Superset reads each table mnemiq reads in it, which '
                                                  r'mnemiq could not confirm for orders'):
        _postgres(superset).execute_arrow(asked)
    assert _tools(superset) == [TABLE_RULES, TABLES_READ]
    assert ("(SELECT * FROM orders OFFSET 0) AS o" in superset.calls[1][1]["sql"]) is ruled  # fenced where ruled


@pytest.mark.parametrize("named", [False, True], ids=["one table named", "both named"])
@pytest.mark.parametrize("ruled", [True, False])
def test_on_postgres_a_wrap_where_mnemiq_reads_no_table_is_never_run(ruled, named):
    """Superset's own rendering of the statement with a rule on every table it reads puts one on the read of its CTE,
    where mnemiq reads no table, for a person under a rule on `orders` and for one under none: nothing is sent, not
    even the dry run. Refused for the model to repair: by that rendering where Superset's reading names only `orders`,
    by that reading where it names the CTE's read too."""
    def read(request):
        return _answered("orders", *(["recent"] if named else []), ruled=_wrapping_a_cte_read(request["sql"]))

    superset = _Superset(rules={"orders": ruled}, read=read,
                         executed=lambda sql: _wrapping_a_cte_read(sql, "region = 'west'"))
    said = ("Superset reads public.recent in it, which mnemiq does not read" if named else
            r"Superset would run a different statement from this one: it reads recent AS r otherwise than mnemiq does")
    with pytest.raises(SupersetQueryFailed, match=said):
        _postgres(superset).execute_arrow(PG_WITH["sent"].replace("(SELECT * FROM orders OFFSET 0)", "orders"))
    assert _tools(superset) == [TABLE_RULES, TABLES_READ]


def test_on_postgres_a_cte_superset_reads_as_mnemiq_does_runs():
    """A CTE over a table under a rule, which rc2 reads as mnemiq does: fenced, checked, and sent."""
    superset = _pg_superset(rules={"orders": True})
    _postgres(superset).execute_arrow(PG_WITH["sent"].replace("(SELECT * FROM orders OFFSET 0)", "orders"))
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run", "execute_sql"]
    assert superset.calls[-1][1]["sql"] == PG_WITH["sent"]


@pytest.mark.parametrize(("dialect", "sent", "ran"), [
    ("postgres", "SELECT age(o.placed) AS a FROM orders AS o", "SELECT AGE(o.placed) AS a FROM orders AS o"),
    ("postgres", "SELECT AGE(o.placed) AS a FROM orders AS o", "SELECT age(o.placed) AS a FROM orders AS o"),
    ("postgres", "SELECT Make_Date(2024, 1, 1) AS d FROM orders AS o", "SELECT MAKE_DATE(2024, 1, 1) AS d FROM orders AS o"),
    ("oracle", 'SELECT age(o.placed) AS a FROM orders "O"', 'SELECT AGE(o.placed) AS a FROM orders "O"'),
])
def test_a_function_mnemiq_does_not_model_is_read_by_its_name_as_the_engine_folds_it(dialect, sent, ran):
    """A function sqlglot does not model, its name written bare, which Superset may render in another case (rc2
    upper-cases it, `PG_CASES`' "functions neither models, in either case"): one name to the engine, so one statement."""
    check_executed(sent, ran, rules={"orders": False}, dialect=dialect)


@pytest.mark.parametrize(("sent", "ran"), [
    ('SELECT "age"(o.placed) AS a FROM orders AS o', 'SELECT "AGE"(o.placed) AS a FROM orders AS o'),
    ("SELECT age(o.placed) AS a FROM orders AS o", 'SELECT "AGE"(o.placed) AS a FROM orders AS o'),
    ("SELECT age(o.placed) AS a FROM orders AS o", "SELECT ages(o.placed) AS a FROM orders AS o"),
    ("SELECT agé(o.placed) AS a FROM orders AS o", "SELECT AGÉ(o.placed) AS a FROM orders AS o"),
])
def test_a_function_name_the_engine_reads_otherwise_is_refused(sent, ran):
    """A name quoted on either side, which PostgreSQL keeps as written, another name, and a name holding a character
    PostgreSQL may fold another way: read apart, so refused."""
    with pytest.raises(RefusedStatement, match="Superset would run a different statement from this one"):
        check_executed(sent, ran, rules={"orders": False}, dialect="postgres")


# What mnemiq says where the statement calls a built-in by a quoted name, naming it; and where Superset's rendering
# would, the same words wherever the name stands, naming nothing the rendering holds, since it holds the caller's rules.
QUOTED_SENT = (r'^the statement writes "[^"]+" directly before "\(", a quoted name mnemiq reads as a built-in function '
               r"or type, where Superset may run another one than the engine reads, so it was not sent; write a "
               r"built-in's name without quotes$")
QUOTED_RAN = "^" + re.escape(
    "Superset would run this statement with a quoted name that mnemiq reads as a built-in function, type or keyword, "
    "or with its quotes dropped, or in an optimizer hint, where the engine may run another one than mnemiq reads, so "
    "it was not sent; write the functions the statement calls and the types it casts to another way, or leave out "
    "those it can do without") + "$"
# What mnemiq says where the statement writes a quoted name anywhere else that it does not read as written: a type's
# that names a built-in, where the statement casts, say.
QUOTED_NAME_SENT = (r'^the statement writes "[^"]+", a quoted name mnemiq reads as a built-in type or keyword, or with '
                    r"its quotes dropped, where Superset may run another one than the engine reads, so it was not "
                    r"sent; write a built-in's name without quotes, or, for a name of the schema's own, write that "
                    r"part another way or leave it out$")


@pytest.mark.parametrize(("dialect", "name"), [*(("postgres", name) for name in PG_QUOTED_CALLS),
                                               ("oracle", "CEIL called by a quoted lower-case name")])
def test_a_built_in_called_by_a_quoted_name_is_refused_with_rc2s_answers(dialect, name):
    """rc2's own answers for a statement calling a built-in by a quoted name: one sqlglot builds by a rule of its own
    (CEIL), one of the engine's grammar (COALESCE), one inside a function in FROM. rc2 renders each by its name bare,
    where the engine reads a quoted name as written, so mnemiq sends none of them: refused by the rendering with a rule
    on every table and by the dry run's; on PostgreSQL the adapter sends nothing after `tables_read`."""
    case = (PG_CASES if dialect == "postgres" else CASES)[name]
    rules = _pg_rules if dialect == "postgres" else _rules
    for executed, ruled in ((case["placeholder"], rules(case, every=True)), (case["executed"], rules(case))):
        with pytest.raises(RefusedStatement, match=QUOTED_SENT):
            check_executed(case["sent"], executed, rules=ruled, dialect=dialect)
    if dialect == "postgres":
        superset = _pg_superset(rules={"orders": False})
        with pytest.raises(SupersetQueryFailed, match=QUOTED_SENT):
            _postgres(superset).execute_arrow(case["sent"])
        assert [tool for tool in _tools(superset) if tool != TABLE_RULES] == [TABLES_READ]


@pytest.mark.parametrize(("dialect", "sent"), [
    ("postgres", 'SELECT "CEIL"(o.n) AS a FROM t AS o'),
    ("postgres", 'SELECT "ceil"(o.n) AS a FROM t AS o'),
    ("postgres", 'SELECT "TRIM"(o.s) AS a FROM t AS o'),
    ("postgres", 'SELECT "SUBSTRING"(o.s, 1, 2) AS a FROM t AS o'),
    ("postgres", "SELECT \"STRING_AGG\"(o.s, ',') AS a FROM t AS o"),
    ("postgres", "SELECT \"date_part\"('year', o.d) AS a FROM t AS o"),
    ("postgres", 'SELECT "coalesce"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", 'SELECT "greatest"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", 'SELECT "least"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", 'SELECT "nullif"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", 'SELECT "mod"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", 'SELECT "abs"(o.n) AS a FROM t AS o'),
    ("postgres", 'SELECT "COUNT"(*) FILTER (WHERE o.n > 0) AS n FROM t AS o'),
    ("postgres", 'SELECT "SUM"(o.n) OVER (PARTITION BY o.id) AS a FROM t AS o'),
    ("postgres", 'SELECT x.a FROM (SELECT "CEIL"(o.n) AS a FROM t AS o) AS x'),
    ("postgres", 'WITH c AS (SELECT "coalesce"(o.a, 0) AS a FROM t AS o) SELECT c.a FROM c'),
    ("postgres", 'SELECT g FROM generate_series(1, "CEIL"(3.2)) AS g'),
    ("oracle", 'SELECT "ceil"(o.n) AS a FROM t "O"'),
    ("oracle", 'SELECT "CEIL"(o.n) AS a FROM t "O"'),
    ("oracle", 'SELECT "ABS"(o.n) AS a FROM t "O"'),
    ("oracle", 'SELECT "abs"(o.n) AS a FROM t "O"'),
    ("oracle", "SELECT \"listagg\"(o.n, ',') WITHIN GROUP (ORDER BY o.n) AS a FROM t \"O\""),
    ("oracle", 'SELECT "to_number"(o.n) AS a FROM t "O"'),
    ("postgres", 'SELECT CAST(o.a AS "varchar"(10)) AS a FROM t AS o'),
    ("postgres", 'SELECT o.a::"varchar"(10) AS a FROM t AS o'),
])
def test_a_call_the_statement_makes_by_a_quoted_name_mnemiq_reads_as_a_built_in_is_refused(dialect, sent):
    """A built-in called by a quoted name, however sqlglot builds the call (by a rule of its own, as an operator, as a
    function of the engine's grammar), wherever it stands, and a built-in type named so before its modifiers: the
    engine reads the quoted name as written, where sqlglot reads the built-in its name spells, and Superset renders
    that. Refused, whether Superset's rendering writes it by its name bare, as rc2 renders it (here, as mnemiq's
    sqlglot does), or as the statement wrote it."""
    for ran in (sqlglot.parse_one(sent, read=dialect).sql(dialect=dialect), sent):
        with pytest.raises(RefusedStatement, match=QUOTED_SENT):
            check_executed(sent, ran, rules={"t": False}, dialect=dialect)


@pytest.mark.parametrize(("dialect", "name"), [*(("postgres", name) for name in PG_QUOTED_TYPES),
                                               ("oracle", "a built-in type named by a quoted name in a cast")])
def test_a_built_in_type_named_by_a_quoted_name_is_refused_with_rc2s_answers(dialect, name):
    """rc2's own answers for a statement casting to a built-in type named by a quoted name, by CAST and by `::`, with
    no modifiers after it: rc2 renders the type by its name bare, where the engine reads a quoted name as written, so
    mnemiq sends none of them: refused by the rendering with a rule on every table and by the dry run's; on PostgreSQL
    the adapter sends nothing after `tables_read`."""
    case = (PG_CASES if dialect == "postgres" else CASES)[name]
    rules = _pg_rules if dialect == "postgres" else _rules
    for executed, ruled in ((case["placeholder"], rules(case, every=True)), (case["executed"], rules(case))):
        with pytest.raises(RefusedStatement, match=QUOTED_NAME_SENT):
            check_executed(case["sent"], executed, rules=ruled, dialect=dialect)
    if dialect == "postgres":
        superset = _pg_superset(rules={"orders": False})
        with pytest.raises(SupersetQueryFailed, match=QUOTED_NAME_SENT):
            _postgres(superset).execute_arrow(case["sent"])
        assert [tool for tool in _tools(superset) if tool != TABLE_RULES] == [TABLES_READ]


# A quoted name the statement writes where mnemiq does not read it as written, but before "(": a built-in type's where
# the statement casts (by CAST, TRY_CAST, `::` or CONVERT, with an array's brackets after it or none) or where a call
# returns one, a keyword's, an argument's name, an operator's schema, and on Oracle a type of the schema's own, whose
# quotes mnemiq's parse drops.
QUOTED_TYPES = [
    ("postgres", 'SELECT CAST(o.a AS "INTEGER") AS a FROM t AS o'),
    ("postgres", 'SELECT o.a::"INTEGER" AS a FROM t AS o'),
    ("postgres", 'SELECT o.a :: "int4" AS a FROM t AS o'),
    ("postgres", 'SELECT 1::"INTEGER" AS a'),
    ("postgres", 'SELECT o.a::"text"[] AS a FROM t AS o'),
    ("postgres", 'SELECT CAST(o.a AS "INTEGER" ARRAY) AS a FROM t AS o'),
    ("postgres", 'SELECT CAST(o.a AS "timestamp with time zone") AS a FROM t AS o'),
    ("postgres", 'SELECT TRY_CAST(o.a AS "INTEGER") AS a FROM t AS o'),
    ("postgres", 'SELECT CONVERT(o.a, "INTEGER") AS a FROM t AS o'),
    ("postgres", 'SELECT o.a::"INTEGER"::text AS a FROM t AS o'),
    ("postgres", 'SELECT x.a FROM (SELECT CAST(o.a AS "NUMERIC") AS a FROM t AS o) AS x'),
    ("postgres", "SELECT JSON_VALUE(o.j, '$.a' RETURNING \"INTEGER\") AS a FROM t AS o"),
    ("postgres", 'SELECT o.a FROM t AS o WHERE CAST(o.a AS "BIGINT") > 0'),
    ("postgres", 'SELECT o.a FROM t AS o ORDER BY o.a::"INTEGER"'),
    ("postgres", 'SELECT EXTRACT("year" FROM o.d) AS y FROM t AS o'),
    ("postgres", 'SELECT make_interval("days" => o.n) AS a FROM t AS o'),
    ("postgres", 'SELECT o.a OPERATOR("pg_catalog".+) 1 AS a FROM t AS o'),
    ("oracle", 'SELECT CAST(o.a AS "NUMBER") AS a FROM t "O"'),
    ("oracle", 'SELECT CAST(o.a AS "varchar2") AS a FROM t "O"'),
    ("oracle", "SELECT JSON_VALUE(o.j, '$.a' RETURNING \"NUMBER\") AS a FROM t \"O\""),
    ("oracle", 'SELECT CAST(o.a AS "Shape_T") AS a FROM t "O"'),
    ("oracle", 'SELECT CAST(o.a AS shop."Shape_T") AS a FROM t "O"'),
]


@pytest.mark.parametrize(("dialect", "sent"), QUOTED_TYPES)
def test_a_quoted_name_the_statement_writes_that_mnemiq_does_not_read_as_written_is_refused(dialect, sent):
    """A built-in type named by a quoted name with no modifiers after it, wherever the statement casts or names a type,
    and a keyword, an argument's name or an operator's schema written quoted: sqlglot reads the type its name spells,
    or keeps the name as text, the quotes dropped, and Superset renders that, where the engine reads a quoted name as
    written. And on Oracle, a type of the schema's own named so,
    whose quotes the parse drops: Superset renders the name bare, which Oracle reads in upper case. Refused, whether
    Superset's rendering writes the name bare, as rc2 renders it (here, as mnemiq's sqlglot does), or as the statement
    wrote it."""
    for ran in (sqlglot.parse_one(sent, read=dialect).sql(dialect=dialect), sent):
        with pytest.raises(RefusedStatement, match=QUOTED_NAME_SENT):
            check_executed(sent, ran, rules={"t": False}, dialect=dialect)


@pytest.mark.parametrize(("dialect", "sent"), QUOTED_TYPES)
def test_a_quoted_name_superset_would_write_that_mnemiq_does_not_read_as_written_is_refused(dialect, sent):
    """The other way: the statement writes the built-in type, the keyword, the argument's name, the operator's schema
    or the type of the schema's own bare, and Superset's rendering writes it quoted, which the engine reads as written:
    refused, naming nothing the rendering holds."""
    bare = sqlglot.parse_one(sent, read=dialect).sql(dialect=dialect)
    with pytest.raises(RefusedStatement, match=QUOTED_RAN):
        check_executed(bare, sent, rules={"t": False}, dialect=dialect)


@pytest.mark.parametrize(("dialect", "sent"), [
    ("postgres", 'SELECT CAST(o.a AS "my_type") AS a FROM t AS o'),
    ("postgres", 'SELECT o.a::"my_type" AS a FROM t AS o'),
    ("postgres", 'SELECT o.a::"Shape_T"[] AS a FROM t AS o'),
    ("postgres", 'SELECT CAST(o.a AS public."my_type") AS a FROM t AS o'),
    ("postgres", 'SELECT CAST(o.a AS "public"."my_type") AS a FROM t AS o'),
    ("postgres", 'SELECT CAST(o.a AS pg_catalog."int4") AS a FROM t AS o'),
    ("postgres", 'SELECT o."INTEGER" AS "NUMERIC" FROM t AS o ORDER BY o."INTEGER" COLLATE "C"'),
    ("postgres", 'SELECT "o".a FROM t AS "o" WHERE "o"."timestamp" IS NOT NULL'),
    ("oracle", 'SELECT "O"."NUMBER" AS "INTEGER" FROM t "O"'),
])
def test_a_quoted_name_mnemiq_reads_as_written_is_compared_as_written(dialect, sent):
    """A quoted name mnemiq reads as a name, wherever it stands: a type of the schema's own on PostgreSQL, by its name
    or by its schema too (and a type of PostgreSQL's own called by its schema), a column, an alias, a collation, a
    qualifier. Compared as written, with the rest of the statement: a rendering as sent passes."""
    check_executed(sent, sent, rules={"t": False}, dialect=dialect)


# A statement writing a quoted name of a built-in type (`quoted`, after `head`), beside a VECTOR whose string modifier
# sqlglot reads a type from: the type's names carry offsets into the literal, which spaces before `inner` put at the
# quoted name's own offsets in the statement, spelling it. `tail` holds the literal as `{literal}`.
COINCIDING = [
    ("postgres", "SELECT CAST(o.a AS ", '"INTEGER"', 'STRUCT<"INTEGER" INT>',
     ") AS a, o.b::VECTOR({literal}, 3) AS b FROM t AS o"),
    ("postgres", "SELECT CAST(o.a AS ", '"INTEGER"', 'OBJECT("INTEGER" INT)',
     ") AS a, o.b::VECTOR({literal}, 3) AS b FROM t AS o"),
    ("postgres", "SELECT CAST(o.a AS ", '"INTEGER"', 'ENUM("INTEGER")',
     ") AS a, o.b::VECTOR({literal}, 3) AS b FROM t AS o"),
    ("oracle", "SELECT CAST(o.a AS ", '"NUMBER"', 'STRUCT<"NUMBER" INT>',
     ') AS a, CAST(o.b AS VECTOR({literal}, 3)) AS b FROM t "O"'),
]


def _coinciding(dialect: str, head: str, quoted: str, inner: str, tail: str) -> str:
    """The statement `COINCIDING` describes, checked to hold the coincidence it is built for: a name inside a type
    placed, as `marks.placed_in_a_type` reads a place, at the statement's own quoted name."""
    from mnemiq.sql.marks import parse_one, placed_in_a_type, token_places

    literal = "'" + " " * (len(head) - inner.index(quoted)) + inner + "'"
    sent = head + quoted + tail.format(literal=literal)
    places = token_places(sent, dialect)
    at = (len(head), len(head) + len(quoted) - 1)
    assert places[at] == quoted.strip('"')
    assert [placed_in_a_type(name, places) for name in parse_one(sent, read=dialect).find_all(exp.Identifier)
            if name.find_ancestor(exp.DataType) is not None] == [at]
    return sent


@pytest.mark.parametrize(("dialect", "head", "quoted", "inner", "tail"), COINCIDING)
def test_a_name_of_a_type_read_from_a_literal_holds_no_quoted_name_of_the_statement_as_written(dialect, head, quoted,
                                                                                               inner, tail):
    """A name inside a type that sqlglot read from a literal's text stands at offsets into that text: there it may
    spell the statement's own quoted name at that name's very offsets, but the statement's parse did not place it
    there, so it holds nothing of the statement. The quoted built-in type's name is refused, as it is without the
    literal, by `check_executed` and by `check_unruled` (Superset's rendering here as sent: mnemiq's own sqlglot writes
    such a VECTOR in a way it cannot read back)."""
    sent = _coinciding(dialect, head, quoted, inner, tail)
    for check in (lambda: check_executed(sent, sent, rules={"t": False}, dialect=dialect),
                  lambda: check_unruled(sent, sent, dialect=dialect)):
        with pytest.raises(RefusedStatement, match=QUOTED_NAME_SENT):
            check()


@pytest.mark.parametrize(("dialect", "head", "quoted", "inner", "tail"), COINCIDING)
def test_a_name_of_a_type_read_from_a_literal_holds_no_quoted_name_of_superset_s_rendering(dialect, head, quoted,
                                                                                         inner, tail):
    """The other way: the statement writes the built-in type bare, and Superset's rendering writes it quoted beside the
    same literal, whose type's name stands at the quoted name's offsets in the rendering: refused, naming nothing the
    rendering holds, by `check_executed` and by `check_unruled`."""
    ran = _coinciding(dialect, head, quoted, inner, tail)
    sent = ran.replace(quoted, quoted.strip('"'), 1)
    for check in (lambda: check_executed(sent, ran, rules={"t": False}, dialect=dialect),
                  lambda: check_unruled(sent, ran, dialect=dialect)):
        with pytest.raises(RefusedStatement, match=QUOTED_RAN):
            check()


def test_on_postgres_a_name_of_a_type_read_from_a_literal_is_never_sent():
    """Through the adapter: the statement is refused once `tables_read` has answered, before any dry run."""
    sent = _coinciding(*COINCIDING[0])
    superset = _Superset()
    with pytest.raises(SupersetQueryFailed, match=QUOTED_NAME_SENT):
        _postgres(superset).execute_arrow(sent)
    assert _tools(superset) == [TABLE_RULES, TABLES_READ]


def test_a_name_the_text_s_own_reading_did_not_place_holds_no_quoted_name():
    """A name of the tree, outside any type, spelling a quoted name of the text and placed at that name's offsets, but
    not by the text's own parse (here moved there, as a name read from another text would carry its offsets): the
    quoted name is not held by it, and is refused; at its own place, a name holds its token."""
    from mnemiq.sql.marks import parse_one
    from mnemiq.superset.executed import _quoted_built_in

    text = 'SELECT CAST(o.a AS "INTEGER") AS a FROM t AS o'
    tree = parse_one(text, read="postgres")
    assert _quoted_built_in(text, tree, "postgres") == ('"INTEGER"', False)
    alias = tree.find(exp.Alias).args["alias"]
    alias.set("this", "INTEGER")
    alias.meta["start"], alias.meta["end"] = 19, 27
    assert _quoted_built_in(text, tree, "postgres") == ('"INTEGER"', False)
    held = 'SELECT o.a AS "INTEGER" FROM t AS o'
    assert _quoted_built_in(held, parse_one(held, read="postgres"), "postgres") is None


# An optimizer hint holding a quoted name: a comment opening with "+", wherever it stands, which an engine may read as
# a hint (Oracle's `/*+` after SELECT, which sqlglot reads as a hint, and `--+`, which it reads as a comment, as it does
# a `/*+` anywhere else; PostgreSQL's hint extensions read `/*+`). sqlglot keeps a hint as text, reads it by a parser of
# its own, which places no name in it, or keeps it as a comment.
HINTED = [
    ("oracle", 'SELECT /*+ INDEX("O" "ORDERS_IX") */ o.a FROM t "O"'),
    ("oracle", 'SELECT /*+ FULL("O") */ o.a FROM t "O"'),
    ("oracle", 'SELECT /*+ LEADING(o) USE_NL("O") */ o.a FROM t "O"'),
    ("oracle", 'SELECT --+ INDEX("O" "ORDERS_IX")\n o.a FROM t "O"'),
    ("oracle", 'SELECT x.a FROM (SELECT /*+ FULL("O") */ o.a FROM t "O") x'),
    ("oracle", 'SELECT DISTINCT /*+ FULL("O") */ o.a FROM t "O"'),
    ("oracle", 'SELECT ALL /*+ FULL("O") */ o.a FROM t "O"'),
    ("oracle", '/*+ FULL("O") */ SELECT o.a FROM t "O"'),
    ("oracle", 'SELECT /*+ PARALLEL(2) */ /*+ FULL("O") */ o.a FROM t "O"'),
    ("postgres", 'SELECT /*+ IndexScan("o" "orders_ix") */ o.a FROM t AS o'),
    ("postgres", 'SELECT --+ SeqScan("o")\n o.a FROM t AS o'),
    ("postgres", 'SELECT DISTINCT /*+ SeqScan("o") */ o.a FROM t AS o'),
]
HINT_SENT = "^" + re.escape(
    "the statement writes a quoted name inside an optimizer hint, where mnemiq cannot read the name as the engine "
    "does, so it was not sent; leave the hint out") + "$"


@pytest.mark.parametrize(("dialect", "sent"), HINTED)
def test_a_quoted_name_in_an_optimizer_hint_the_statement_writes_is_refused(dialect, sent):
    """mnemiq's parse holds no name of a hint at its place, so a quoted name there is not held as written: refused,
    whether Superset's rendering writes the hint as sqlglot does or as the statement wrote it, by `check_executed` and
    by `check_unruled`."""
    for ran in (sqlglot.parse_one(sent, read=dialect).sql(dialect=dialect), sent):
        for check in (lambda: check_executed(sent, ran, rules={"t": False}, dialect=dialect),
                      lambda: check_unruled(sent, ran, dialect=dialect)):
            with pytest.raises(RefusedStatement, match=HINT_SENT):
                check()


@pytest.mark.parametrize(("dialect", "sent", "ran"), [
    ("oracle", 'SELECT o.a FROM t "O"', 'SELECT --+ FULL("O")\n o.a FROM t "O"'),
    ("oracle", "SELECT o.id FROM orders o",
     'SELECT o.id FROM (SELECT * FROM orders WHERE id IN (SELECT /*+ FULL("R") */ r.id FROM regions "R")) o'),
    ("oracle", 'SELECT /*+ PARALLEL(2) */ o.a FROM t "O"', 'SELECT /*+ PARALLEL(2) */ /*+ FULL("O") */ o.a FROM t "O"'),
    ("postgres", "SELECT o.a FROM t AS o", 'SELECT /*+ IndexScan("o") */ o.a FROM t AS o'),
    ("postgres", "SELECT o.id FROM orders AS o",
     'SELECT o.id FROM (SELECT * FROM orders WHERE id IN (SELECT /*+ SeqScan("r") */ r.id FROM regions AS r)) AS o'),
])
def test_a_quoted_name_in_an_optimizer_hint_of_superset_s_rendering_is_refused_naming_nothing_of_it(dialect, sent,
                                                                                                   ran):
    """The other way: Superset's rendering writes a hint holding a quoted name where the statement writes none, as a
    comment or inside a row rule's wrap, neither of which the comparison reads: refused in the fixed sentence, which
    names nothing of the rendering, by `check_executed` and by `check_unruled`."""
    for check in (lambda: check_executed(sent, ran, rules={"t": False, "orders": True}, dialect=dialect),
                  lambda: check_unruled(sent, ran, dialect=dialect)):
        with pytest.raises(RefusedStatement, match=QUOTED_RAN) as refused:
            check()
        assert not {"full", "indexscan", "seqscan", "regions"} & _words(refused.value), refused.value


@pytest.mark.parametrize(("dialect", "sent"), [
    ("oracle", 'SELECT /*+ FULL(o) INDEX(o orders_ix) */ o.a FROM t "O"'),
    ("oracle", 'SELECT /* the "O" alias */ o.a FROM t "O"'),
    ("postgres", 'SELECT /*+ SeqScan(o) */ o.a FROM t AS o'),
    ("postgres", 'SELECT o.a FROM t AS o -- read "o" whole'),
])
def test_a_hint_with_no_quoted_name_and_a_comment_that_is_no_hint_are_compared_as_ever(dialect, sent):
    """A hint holding no quoted name, and a comment opening with no "+", which no engine reads as a hint, quoted name
    or not: a rendering as sent passes."""
    check_executed(sent, sent, rules={"t": False}, dialect=dialect)


def test_on_postgres_a_quoted_name_in_an_optimizer_hint_is_never_sent():
    """Through the adapter: the statement is refused once `tables_read` has answered, before any dry run."""
    superset = _Superset()
    with pytest.raises(SupersetQueryFailed, match=HINT_SENT):
        _postgres(superset).execute_arrow('SELECT /*+ IndexScan("o" "orders_ix") */ o.a FROM t AS o')
    assert _tools(superset) == [TABLE_RULES, TABLES_READ]


def test_the_statements_refusal_names_the_quoted_name_it_writes_a_types_as_a_calls():
    """The statement's own quoted name is the statement's: the refusal names it, saying what the statement writes, so
    it is true of a type's name as of a call's."""
    for sent, named in (('SELECT CAST(o.a AS "varchar"(10)) AS a FROM t AS o', '"varchar" directly before "("'),
                        ('SELECT "CEIL"(o.n) AS a FROM t AS o', '"CEIL" directly before "("'),
                        ('SELECT CAST(o.a AS "INTEGER") AS a FROM t AS o', '"INTEGER", a quoted name'),
                        ('SELECT o.a::"int4" AS a FROM t AS o', '"int4", a quoted name')):
        with pytest.raises(RefusedStatement) as refused:
            check_executed(sent, sent, rules={"t": False}, dialect="postgres")
        assert str(refused.value).startswith(f"the statement writes {named}"), refused.value


@pytest.mark.parametrize(("dialect", "sent", "ran"), [
    ("postgres", "SELECT CEIL(o.n) AS a FROM t AS o", 'SELECT "CEIL"(o.n) AS a FROM t AS o'),
    ("postgres", "SELECT CEIL(o.n) AS a FROM t AS o", 'SELECT "ceil"(o.n) AS a FROM t AS o'),
    ("postgres", "SELECT COALESCE(o.a, o.b) AS a FROM t AS o", 'SELECT "coalesce"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", "SELECT ABS(o.n) AS a FROM t AS o", 'SELECT "abs"(o.n) AS a FROM t AS o'),
    ("postgres", "SELECT ABS(o.n) AS a FROM t AS o", 'SELECT "ABS"(o.n) AS a FROM t AS o'),
    ("postgres", "SELECT o.a % o.b AS a FROM t AS o", 'SELECT "mod"(o.a, o.b) AS a FROM t AS o'),
    ("postgres", "SELECT g FROM GENERATE_SERIES(1, CEIL(3.2)) AS g",
     'SELECT g FROM (SELECT * FROM GENERATE_SERIES(1, "CEIL"(3.2)) WHERE 1 = 1) AS g'),
    ("oracle", 'SELECT CEIL(o.n) AS a FROM t "O"', 'SELECT "CEIL"(o.n) AS a FROM t "O"'),
])
def test_a_call_superset_would_make_by_a_quoted_name_mnemiq_reads_as_a_built_in_is_refused(dialect, sent, ran):
    """The other way: the statement calls a built-in by its name bare, and Superset's rendering by a quoted name,
    which the engine reads as written: refused, inside Superset's wrap of a function in FROM too."""
    with pytest.raises(RefusedStatement, match=QUOTED_RAN):
        check_executed(sent, ran, rules={"t": False}, dialect=dialect)


@pytest.mark.parametrize(("dialect", "sent"), [
    ("postgres", 'SELECT "my_fn"(o.n) AS a FROM t AS o'),
    ("postgres", 'SELECT pg_catalog."CEIL"(o.n) AS a FROM t AS o'),
    ("postgres", 'SELECT x.a FROM (SELECT o.n FROM t AS o) AS "x"("a")'),
    ("postgres", 'WITH "c"("a") AS (SELECT o.n FROM t AS o) SELECT c.a FROM "c"'),
    ("oracle", 'SELECT "PKG"."FN"(o.n) AS a FROM t "O"'),
])
def test_a_quoted_name_before_a_parenthesis_mnemiq_reads_as_a_name_is_compared_as_written(dialect, sent):
    """A quoted name before "(" that mnemiq reads as a name, not a built-in: a function sqlglot does not model, one
    called by its schema, a derived table's or a CTE's name with its columns. Compared as written, with the rest of the
    statement: a rendering as sent passes."""
    check_executed(sent, sent, rules={"t": False}, dialect=dialect)


def test_a_catalogue_read_calling_a_built_in_by_a_quoted_name_is_refused():
    """`check_unruled` holds a catalogue read to the same reading of a call, or a type, by a quoted name, each way."""
    with pytest.raises(RefusedStatement, match=QUOTED_SENT):
        check_unruled('SELECT "CEIL"(o.n) AS a FROM t AS o', "SELECT CEIL(o.n) AS a FROM t AS o", dialect="postgres")
    with pytest.raises(RefusedStatement, match=QUOTED_RAN):
        check_unruled("SELECT CEIL(o.n) AS a FROM t AS o", 'SELECT "CEIL"(o.n) AS a FROM t AS o', dialect="postgres")
    with pytest.raises(RefusedStatement, match=QUOTED_NAME_SENT):
        check_unruled('SELECT o.n::"int4" AS a FROM t AS o', "SELECT CAST(o.n AS INT) AS a FROM t AS o",
                      dialect="postgres")
    with pytest.raises(RefusedStatement, match=QUOTED_RAN):
        check_unruled("SELECT CAST(o.n AS INT) AS a FROM t AS o", 'SELECT o.n::"int4" AS a FROM t AS o',
                      dialect="postgres")


# A row rule calling a built-in by a quoted name, as Superset's rendering holds it in the wrap of each table it applies
# to: rc2 keeps such a name quoted where its sqlglot models no function by it ("btrim" and "json_value" here, which
# mnemiq's sqlglot models), as it renders the rule `"btrim"(region) = 'west'` on `orders`: `RULE`. The last rule casts
# to a built-in type named by a quoted name, as a Superset that keeps a type's quotes would render it.
RULE = "\"BTRIM\"(region) = 'west'"
# Words of `RULE`, and of the other rules below, that no refusal may hold.
RULE_WORDS = {"btrim", "json_value", "region", "doc", "west", "integer"}
RULED = [
    ("postgres", "SELECT o.id FROM orders AS o", f"SELECT o.id FROM (SELECT * FROM orders WHERE {RULE}) AS o"),
    ("postgres", "SELECT o.id FROM orders AS o",
     "SELECT o.id FROM (SELECT * FROM orders WHERE \"JSON_VALUE\"(doc, '$.r') = 'west') AS o"),
    ("postgres", "SELECT UPPER(o.status) AS s FROM orders AS o",
     f"SELECT UPPER(o.status) AS s FROM (SELECT * FROM orders WHERE {RULE}) AS o"),
    ("postgres", "SELECT o.id, c.name FROM orders AS o JOIN customers AS c ON c.id = o.customer_id",
     f"SELECT o.id, c.name FROM (SELECT * FROM orders WHERE {RULE}) AS o "
     f"JOIN (SELECT * FROM customers WHERE {RULE}) AS c ON c.id = o.customer_id"),
    ("oracle", "SELECT o.id FROM orders o",
     "SELECT o.id FROM (SELECT * FROM orders WHERE \"JSON_VALUE\"(doc, '$.r') = 'west') o"),
    ("postgres", "SELECT o.id FROM orders AS o",
     'SELECT o.id FROM (SELECT * FROM orders WHERE CAST(region AS "INTEGER") = 1) AS o'),
]


def _words(said: object) -> set[str]:
    return set(re.findall(r"\w+", str(said).lower()))


@pytest.mark.parametrize(("dialect", "sent", "ran"), RULED)
def test_a_row_rule_calling_a_built_in_by_a_quoted_name_is_refused_naming_nothing_of_it(dialect, sent, ran):
    """Superset's rendering holds each row rule that applies to the caller: one that calls a built-in by a quoted name,
    or casts to one, is refused, as such a name anywhere in the rendering is, and the refusal names nothing of the rule,
    the name included, whether the statement is held to it (`check_executed`) or read as a catalogue read
    (`check_unruled`).
    Nothing in it says where in the rendering the name stood."""
    for check in (lambda: check_executed(sent, ran, rules={"orders": True, "customers": True}, dialect=dialect),
                  lambda: check_unruled(sent, ran, dialect=dialect)):
        with pytest.raises(RefusedStatement, match=QUOTED_RAN) as refused:
            check()
        assert not RULE_WORDS & _words(refused.value), refused.value


def test_on_postgres_a_row_rule_calling_a_built_in_by_a_quoted_name_reaches_the_model_naming_nothing_of_it():
    """Through the adapter and the runner: the dry run renders the caller's rule on `orders`, which calls a built-in by a
    quoted name. The statement is not run, and what the model is told, the adapter's refusal and the runner's error,
    names nothing of the rule."""
    def under_the_rule(sql: str) -> str:
        return ruled_as_rc2(sql).replace("WHERE 1 = 1", f"WHERE {RULE}")

    asked = "SELECT o.id FROM orders AS o WHERE o.status = 'open'"
    superset = _Superset(rules={"orders": True}, executed=under_the_rule)
    with pytest.raises(SupersetQueryFailed, match=QUOTED_RAN) as refused:
        _postgres(superset).execute_arrow(asked)
    assert not RULE_WORDS & _words(refused.value), refused.value
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run"]
    with pytest.raises(ExecutionError) as ended:
        run(_postgres(_Superset(rules={"orders": True}, executed=under_the_rule)), asked)
    assert not RULE_WORDS & (_words(ended.value) | _words(ended.value.source_detail)), ended.value
    assert re.search(QUOTED_RAN, ended.value.source_detail), ended.value.source_detail


@pytest.mark.parametrize(("sent", "read"), [
    ("SELECT 1 AS one", {("live", "public", "orders")}),
    ("SELECT o.id FROM orders AS o", {("live", "public", "orders"), ("live", "public", "customers")}),
    ("SELECT o.id FROM public.orders AS o", {("live", "public", "orders"), ("live", "sales", "orders")}),
    ("SELECT o.id FROM live.public.orders AS o", {("live", "public", "orders"), ("other", "public", "orders")}),
])
def test_on_postgres_a_table_superset_reads_and_mnemiq_does_not_is_refused(sent, read):
    """Superset's reading names a table mnemiq does not read in the statement, under the schema and catalog that
    qualify it: refused, naming it, whatever Superset's rendering shows."""
    with pytest.raises(RefusedStatement, match="Superset reads .* in it, which mnemiq does not read"):
        check_tables_read(sent, frozenset(read), schema="public", dialect="postgres")


@pytest.mark.parametrize(("sent", "read"), [
    ("SELECT o.id FROM orders AS o", {("live", "public", "orders")}),
    ("SELECT o.id FROM public.orders AS o JOIN orders AS p ON p.id = o.id", {("live", "public", "orders")}),
    ("SELECT o.id FROM live.public.orders AS o", {("live", "public", "orders")}),
    ("SELECT g FROM GENERATE_SERIES(1, 3) AS g", set()),
])
def test_on_postgres_each_table_superset_reads_that_mnemiq_reads_passes(sent, read):
    check_tables_read(sent, frozenset(read), schema="public", dialect="postgres")


@pytest.mark.parametrize(("sent", "read", "refused"), [
    ("SELECT o.id FROM public.orders AS o", {("live", "public", "orders"), ("other", "public", "orders")},
     "Superset reads public.orders in it in more than one catalog"),
    ("SELECT o.id FROM orders AS o", {("live", "public", "orders"), ("other", "public", "orders")},
     "Superset reads orders in it in more than one catalog"),
    ("SELECT o.id FROM orders AS o", {("live", "public", "orders"), (None, "public", "orders")},
     "Superset reads orders in it in more than one catalog"),
    ("SELECT o.id FROM orders AS o JOIN public.lines AS l ON l.order_id = o.id",
     {("live", "public", "orders"), ("other", "public", "lines")},
     "Superset reads (orders|public.lines) in it in another catalog than another such table"),
    ("SELECT o.id FROM orders AS o JOIN other.public.orders AS p ON p.id = o.id",
     {("live", "public", "orders"), ("other", "public", "orders")},
     "Superset reads orders in it in more than one catalog"),
], ids=["named by its schema", "unqualified", "one with no catalog", "two tables, two catalogs",
        "beside its namesake in another catalog"])
def test_on_postgres_a_table_named_with_no_catalog_is_read_in_one_catalog(sent, read, refused):
    """Superset qualifies each table a statement names no catalog of by one catalog, the database's own: so the tables
    of Superset's reading that one such table mnemiq reads matches are of one catalog, and so are those every such
    table matches. Superset's reading holding two (one with none among them) is refused, naming the table, though
    each table of it matches one mnemiq reads and each table mnemiq reads matches one of it."""
    with pytest.raises(RefusedStatement, match=f"^mnemiq sends a statement to Superset only when .*{refused}, so it "
                                               "was not sent; write the statement another way$"):
        check_tables_read(sent, frozenset(read), schema="public", dialect="postgres")


@pytest.mark.parametrize(("sent", "read"), [
    ("SELECT o.id FROM orders AS o JOIN public.lines AS l ON l.order_id = o.id",
     {("live", "public", "orders"), ("live", "public", "lines")}),
    ("SELECT o.id FROM orders AS o JOIN other.public.lines AS l ON l.order_id = o.id",
     {("live", "public", "orders"), ("other", "public", "lines")}),
    ("SELECT o.id FROM live.public.orders AS o JOIN other.public.orders AS p ON p.id = o.id",
     {("live", "public", "orders"), ("other", "public", "orders")}),
], ids=["one catalog", "a table named by another catalog", "each named by its catalog"])
def test_on_postgres_tables_named_with_no_catalog_read_in_one_catalog_pass(sent, read):
    """The tables mnemiq reads with no catalog, matched in one catalog together; a table named by its catalog, in that
    one, whichever it is."""
    check_tables_read(sent, frozenset(read), schema="public", dialect="postgres")


def test_on_postgres_a_table_superset_reads_in_two_catalogs_is_never_sent():
    """Through the adapter: Superset's reading answers `orders` in two catalogs for a statement naming it with none.
    Nothing is sent after `tables_read`, not the dry run nor the statement."""
    superset = _Superset(read=lambda request: {
        "tables": [{"catalog": catalog, "schema": "public", "table": "orders"} for catalog in ("live", "other")],
        "ruled": ruled_as_rc2(request["sql"])})
    with pytest.raises(SupersetQueryFailed, match="Superset reads orders in it in more than one catalog"):
        _postgres(superset).execute_arrow("SELECT o.id FROM orders AS o")
    assert [tool for tool in _tools(superset) if tool != TABLE_RULES] == [TABLES_READ]


def test_on_postgres_a_statement_superset_reads_a_table_in_where_mnemiq_reads_none_is_never_sent():
    """`SELECT 1 AS one`, which reads no table, where Superset's reading names one and its renderings show the statement
    as sent: nothing is sent, not the dry run nor the statement."""
    superset = _Superset(read=lambda request: _answered("orders", ruled=request["sql"]))
    with pytest.raises(SupersetQueryFailed, match="Superset reads .* in it, which mnemiq does not read"):
        _postgres(superset).execute_arrow("SELECT 1 AS one")
    assert "execute_sql" not in [tool for tool, _ in superset.calls], superset.calls


@pytest.mark.parametrize(("dialect", "sent", "written"), [
    ("postgres", PG_CASES["Superset's limit"]["sent"], "LIMIT n"),
    ("oracle", RC2["cases"]["Superset's limit"]["sent"], "FETCH FIRST n ROWS ONLY"),
])
def test_a_row_limit_superset_would_not_keep_is_refused_in_the_dialects_words(dialect, sent, written):
    """Superset would run the statement with its own row limit, not the 7 rows asked: refused, saying how to write a
    row limit in the statement's own dialect."""
    with pytest.raises(RefusedStatement, match="another row limit than the 7 rows asked") as refused:
        check_executed(sent, sent, rules={"orders": False}, dialect=dialect, limit=7)
    assert str(refused.value).endswith(f"state the row limit as {written}"), refused.value


@pytest.mark.parametrize("name", ["a function in FROM", "a function in FROM beside a table",
                                  "a function neither models in FROM"])
def test_on_postgres_a_function_in_from_is_sent(name):
    """A function in FROM (`generate_series`), which rc2 reads as a table with no name and wraps under the placeholder
    rule but under no real one: it is no table a rule is keyed by, so the checks neither look for it among the tables
    Superset reads nor ask that it be wrapped, and the statement is sent."""
    case = PG_CASES[name]
    assert ["live", "public", ""] in case["tables"], case["tables"]
    superset = _pg_superset()
    _postgres(superset).execute_arrow(case["sent"])
    assert [tool for tool in _tools(superset) if tool != TABLE_RULES] == [TABLES_READ, "dry run", "execute_sql"]


def test_on_postgres_a_database_superset_does_not_show_the_caller_ends_the_request():
    """`tables_read` answering that Superset does not show the caller the database (a person with Gamma alone): the
    statement is never sent, and the request ends as Superset's refusal, which no rewrite gets past."""
    from mnemiq.superset.client import SupersetDenied

    superset = _Superset(read={"not_found": "database"})
    adapter = _postgres(superset)
    with pytest.raises(SupersetDenied):
        adapter.execute_arrow("SELECT o.id FROM orders AS o")
    assert isinstance(adapter.terminal_refusal, SupersetDenied)
    assert "execute_sql" not in [tool for tool, _ in superset.calls]


def test_on_postgres_a_ruled_table_superset_runs_bare_is_never_run():
    """`table_rules` says a rule applies to `orders` for this person and Superset's dry run would run it bare: refused,
    and the real call is never made."""
    case = PG_CASES["a fenced table under its rule"]
    superset = _pg_superset(rules={"orders": True})
    superset.executed = lambda sql: sql  # the statement as sent: no rule on `orders`
    with pytest.raises(SupersetQueryFailed, match="could not confirm for orders"):
        _postgres(superset).execute_arrow(case["sent"])
    assert _tools(superset) == [TABLE_RULES, TABLES_READ, "dry run"]


@pytest.mark.parametrize(("missing", "raised"), [("all", ExtensionMissing), ("tables_read", ExtensionOutdated)])
def test_on_postgres_superset_without_tables_read_ends_the_request(missing, raised):
    """Without the extension's `tables_read` (no extension, or one older than 0.3.0) nothing is sent on PostgreSQL
    either: the adapter raises the extension's refusal, remembered as the request's end, and the runner reads it as a
    source that did not answer rather than a statement to repair."""
    masked = SupersetToolError("Error: Internal error in extensions.agenticfabriq.mnemiq.tables_read: An unexpected "
                               "error occurred. Error ID: x.",
                               detail="Error: Internal error in extensions.agenticfabriq.mnemiq.tables_read: An "
                                      "unexpected error occurred. Error ID: x.")

    class _Without(_Superset):
        def call(self, tool, request, *, timeout_s=None):
            if tool == TOOL_PREFIX + "dataset_metrics":
                self.calls.append((tool, request))
                if missing == "all":
                    raise SupersetToolError("masked", detail="Error: Internal error in extensions.agenticfabriq."
                                                             "mnemiq.dataset_metrics: An unexpected error occurred.")
                return {"datasets": []}
            if tool == TABLES_READ:
                self.calls.append((tool, request))
                raise masked
            return super().call(tool, request, timeout_s=timeout_s)

    superset = _Without()
    adapter = _postgres(superset)
    with pytest.raises(raised):
        adapter.execute_arrow("SELECT o.id FROM orders AS o")
    assert isinstance(adapter.terminal_refusal, raised)
    assert "execute_sql" not in [tool for tool, _ in superset.calls]
    with pytest.raises(ExecutionError) as ended:
        run(_postgres(_Without()), "SELECT o.id FROM orders AS o")
    assert isinstance(ended.value, SourceUnavailableError), ended.value


def test_on_postgres_a_catalogue_read_is_not_held_to_tables_read():
    """A read of PostgreSQL's catalogue is sent as written, with no `tables_read` and no dry run: it is taken only where
    Superset's account of how it ran it shows the statement sent with no table under a rule (`_taken_whole`)."""
    superset = _Superset(run={"success": True, "rows": [{"n": 1}], "columns": [{"name": "n", "type": "int64"}],
                              "row_count": 1,
                              "statements": [{"original_sql": "x", "executed_sql": "SELECT 1 AS n FROM pg_catalog.pg_proc",
                                              "row_count": 1}]})
    rows = _postgres(superset)._catalogue_rows("SELECT 1 AS n FROM pg_catalog.pg_proc")
    assert rows == [(1,)]
    assert [tool for tool in _tools(superset) if tool != TABLE_RULES] == ["execute_sql"]


@pytest.mark.parametrize("marker", ["{{", "{%", "{#"])
def test_confirm_sent_never_sends_a_template_marker(superset_oracle, marker):
    """A made dataset's SQL holding a marker Superset renders as a template is refused before any call, as a statement
    the adapter runs is."""
    superset = _Superset()
    with pytest.raises(RefusedStatement, match="which Superset reads as a template marker"):
        _oracle(superset).confirm_sent(f'SELECT o.id FROM orders "O" /* {marker} */')
    assert superset.calls == []


def test_confirm_sent_checks_a_statement_as_superset_would_run_it(superset_oracle):
    """The builder's and the chart check's door, for SQL Superset keeps and runs later (a virtual dataset's): Superset's
    dry run of a statement already in Superset's spelling, checked, and no real call, on either engine."""
    case = CASES["CROSS APPLY"]
    superset = _Superset(executed=case["executed"])
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        _oracle(superset).confirm_sent(case["sent"])
    assert _tools(superset) == [TABLES_READ, "dry run", TABLE_RULES]
    called: list[str] = []
    _oracle(_Superset()).confirm_sent('SELECT o.id FROM orders "O"', before_call=lambda: called.append("renewed"))
    assert called == ["renewed"]
    fenced = PG_CASES["a fenced table under its rule"]["sent"]
    postgres = _pg_superset(rules={"orders": True})
    _postgres(postgres).confirm_sent(fenced, before_call=lambda: called.append("renewed"))
    assert _tools(postgres) == [TABLES_READ, "dry run", TABLE_RULES] and called == ["renewed", "renewed"]


@pytest.mark.parametrize("apart", ["tables", "rendering", "dry run"])
def test_on_postgres_confirm_sent_refuses_sql_superset_reads_apart(apart):
    """A virtual dataset's SQL, as a build sends it (fenced), that Superset reads apart from mnemiq: its reading misses
    the table, its rendering with a rule on every table wraps none, or its dry run runs it bare though a rule applies.
    Refused; nothing is run."""
    case = PG_CASES["a fenced table under its rule"]
    superset = _pg_superset(rules={"orders": True})
    if apart == "tables":
        superset.read = lambda request: _answered(ruled=case["placeholder"])
    elif apart == "rendering":
        superset.read = lambda request: _answered("orders", ruled=request["sql"])
    else:
        superset.executed = lambda sql: sql
    with pytest.raises(RefusedStatement, match="could not confirm for orders"):
        _postgres(superset).confirm_sent(case["sent"])
    assert "execute_sql" not in _tools(superset)

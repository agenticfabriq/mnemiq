"""In Superset mode a table read that a row rule may apply to is read through a derived table ending in OFFSET 0
(ROWNUM > 0 on Oracle), `mnemiq.superset.fence`:

- in each statement the adapter sends, each read on which the extension's `table_rules` says a rule applies to the
  caller, or does not say, and no other;
- in each virtual dataset a build makes, every read; and a build onto a dashboard rewrites so the virtual datasets
  earlier builds made for it, as the build store records them;
- and where a read is fenced, the statement's error reaches the model as its class only.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
import sqlglot

from mnemiq.execute.runner import ExecutionError, run
from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.client import SupersetRefusedCaller, SupersetToolError, SupersetUnavailable
from mnemiq.superset.extension import TOOL_PREFIX
from mnemiq.superset.marker import format_marker
from mnemiq.superset.names import RefusedStatement, from_superset
from mnemiq.superset.payload import SupersetQueryFailed
from mnemiq.superset.planner import BuildPlan, PlannedDataset
from tests.superset_fake import RecordingClient, dry_run_as_sent, empty_catalogue, ruled_as_rc2, tables_read_as_mnemiq

TABLE_RULES = TOOL_PREFIX + "table_rules"
# The statement with each of its reads fenced, as PostgreSQL is sent it.
JOINED_FENCED = ("SELECT o.id, i.n FROM (SELECT * FROM orders OFFSET 0) AS o JOIN (SELECT * FROM items OFFSET 0) AS i "
                 "ON i.order_id = o.id WHERE CAST(o.note AS INTEGER) > 0")
# ... and with only orders' read fenced.
JOINED_ORDERS_FENCED = ("SELECT o.id, i.n FROM (SELECT * FROM orders OFFSET 0) AS o JOIN items AS i ON i.order_id = "
                        "o.id WHERE CAST(o.note AS INTEGER) > 0")
ROWS = {"success": True, "rows": [{"n": 1}], "columns": [{"name": "n", "type": "int64"}], "row_count": 1,
        "affected_rows": None, "execution_time": 0.01, "error": None, "error_type": None}
JOINED = "SELECT o.id, i.n FROM orders o JOIN items AS i ON i.order_id = o.id WHERE CAST(o.note AS INTEGER) > 0"


def _failed(error: str) -> dict:
    return {"success": False, "rows": None, "columns": None, "error": error, "error_type": "GENERIC_DB_ENGINE_ERROR"}


class Superset:
    """Answers the adapter's calls: `table_rules` from `applies` (a table's name to whether a rule applies, a table it
    leaves out answered False), or with `rules` in its place (an answer or an exception, which answers the tool's probe
    too; any other answer leaves the probe refused, as the extension refuses it); the checks a statement is held to,
    on either dialect, with Superset's dry run showing a rule's wrap on each table it reads where `applies` rules any
    (or `wraps` says so), or answered `dry` where given; and every statement run with `answer`."""

    def __init__(self, applies: dict[str, bool] | None = None, *, rules=None, answer=ROWS, dry=None,
                 wraps: bool | None = None) -> None:
        self.applies, self.rules, self.answer, self.dry, self.wraps = applies or {}, rules, answer, dry, wraps

    def __call__(self, request: dict):
        if "kind" in request:
            return empty_catalogue(request)
        if "sql" not in request:
            if self.rules is not None and (request or isinstance(self.rules, Exception)):
                return self.rules
            if "tables" not in request:
                return {"refused": "the request names no tables"}
            return {"tables": [{"table": name, "applies": self.applies.get(name, False)}
                               for name in request["tables"]]}
        if "timeout" not in request:
            return tables_read_as_mnemiq(request)
        if request.get("dry_run"):
            if self.dry is not None:
                return self.dry
            ran = dry_run_as_sent(request)
            if any(self.applies.values()) if self.wraps is None else self.wraps:
                ran["statements"][0]["executed_sql"] = ruled_as_rc2(request["sql"])
            return ran
        return self.answer


def _adapter(superset: Superset, *, dialect: str = "postgres") -> SupersetSqlAdapter:
    adapter = SupersetSqlAdapter(RecordingClient(superset), database_id=7, schema="sales", dialect=dialect)
    return adapter


def _sent(adapter: SupersetSqlAdapter) -> list[str]:
    """The statements run: not a dry run, nor any other tool's call."""
    return [call.request["sql"] for call in adapter.client.calls
            if call.tool == "execute_sql" and not call.request.get("dry_run")]


def _asked(adapter: SupersetSqlAdapter) -> list[dict]:
    return [call.request for call in adapter.client.calls if call.tool == TABLE_RULES]


# ---------------------------------------------------------------- the fence's text, per engine


def fence(*args, **kwargs):
    from mnemiq.superset.fence import fence

    return fence(*args, **kwargs)


def unfence(*args, **kwargs):
    from mnemiq.superset.fence import unfence

    return unfence(*args, **kwargs)


def made_dataset_sql(sql: str) -> str:
    from mnemiq.superset.fence import made_dataset_sql

    return made_dataset_sql(sql)


def made(build_id: str, key: str, dataset_id: int, sql: str):
    from mnemiq.superset.build_store import MadeDataset

    return MadeDataset(build_id, key, dataset_id, sql)


def test_the_fence_is_a_derived_table_ending_in_offset_0_on_postgresql():
    from mnemiq.superset.fence import fence_text

    assert fence_text("orders", "o", "postgres") == "(SELECT * FROM orders OFFSET 0) AS o"
    assert fence(JOINED, dialect="postgres") == JOINED_FENCED


def test_the_fence_is_a_derived_table_reading_rownum_on_oracle():
    from mnemiq.superset.fence import fence_text

    assert fence_text("orders", '"O"', "oracle") == '(SELECT * FROM orders WHERE ROWNUM > 0) "O"'
    assert fence('SELECT "O".id FROM shop.orders "O", items WHERE "O".id = items.order_id', dialect="oracle") == (
        'SELECT "O".id FROM (SELECT * FROM shop.orders WHERE ROWNUM > 0) "O", '
        "(SELECT * FROM items WHERE ROWNUM > 0) items WHERE \"O\".id = items.order_id")


def test_a_table_with_no_alias_is_fenced_under_its_name_as_written():
    """A column qualified by the table's name keeps naming the same columns."""
    assert fence('SELECT "Orders".id FROM shop."Orders"', dialect="postgres") == (
        'SELECT "Orders".id FROM (SELECT * FROM shop."Orders" OFFSET 0) AS "Orders"')


def test_only_the_tables_asked_are_fenced_and_nothing_else_changes():
    sql = ("WITH recent AS (SELECT * FROM orders WHERE id > 10) SELECT r.id FROM recent r "
           "JOIN items i ON i.order_id = r.id JOIN generate_series(1, 3) AS g(n) ON g.n = i.n "
           "WHERE EXISTS (SELECT 1 FROM refunds f WHERE f.order_id = r.id) /* kept */")
    fenced = fence(sql, dialect="postgres", fenced=lambda table: table.name in ("orders", "refunds"))
    assert fenced == ("WITH recent AS (SELECT * FROM (SELECT * FROM orders OFFSET 0) AS orders WHERE id > 10) "
                      "SELECT r.id FROM recent r JOIN items i ON i.order_id = r.id JOIN generate_series(1, 3) AS "
                      "g(n) ON g.n = i.n WHERE EXISTS (SELECT 1 FROM (SELECT * FROM refunds OFFSET 0) AS f "
                      "WHERE f.order_id = r.id) /* kept */")
    assert fence(sql, dialect="postgres", fenced=lambda table: False) == sql


@pytest.mark.parametrize("spliced", [
    "(SELECT * FROM {table} OFFSET 1) AS {alias}",  # not a fence
    "(SELECT * FROM items OFFSET 0) AS {alias}",  # a fence of another table
    "(SELECT * FROM {table} OFFSET 0) AS {alias} WHERE 1 = 0",  # more than a fence
])
def test_a_fenced_text_that_does_not_read_back_as_the_statement_is_refused(monkeypatch, spliced):
    """The fenced text is read again before it is sent: a splice that is not the statement with those tables fenced
    raises, and nothing is sent."""
    import mnemiq.superset.fence as fencing
    from mnemiq.superset.names import UnreadableStatement

    monkeypatch.setattr(fencing, "fence_text", lambda table, alias, dialect: spliced.format(table=table, alias=alias))
    with pytest.raises(UnreadableStatement):
        fencing.fence("SELECT o.id FROM orders AS o", dialect="postgres")
    adapter = _adapter(Superset({"orders": True}))
    with pytest.raises(ExecutionError):
        run(adapter, "SELECT o.id FROM orders AS o")
    assert _sent(adapter) == []


def test_a_read_already_fenced_is_left_as_it_is():
    once = fence(JOINED, dialect="postgres")
    assert fence(once, dialect="postgres") == once
    once = fence('SELECT o.id FROM orders o', dialect="oracle")
    assert fence(once, dialect="oracle") == once


@pytest.mark.parametrize("sql", [
    "SELECT id FROM ONLY orders", "SELECT id FROM orders TABLESAMPLE SYSTEM (10)", "SELECT a FROM orders AS o(a, b)",
    "SELECT id FROM (orders) AS o", "SELECT shop.orders.id FROM shop.orders"])
def test_a_read_the_fence_cannot_hold_is_not_sent(sql):
    with pytest.raises(RefusedStatement, match="not sent"):
        fence(sql, dialect="postgres")


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
def test_unfence_reads_each_fenced_table_as_itself(dialect):
    """The deciders read SQL Superset holds with each fence taken away (`from_superset`), which reads the same rows."""
    sql = 'SELECT o.id FROM orders o LEFT JOIN items i ON i.order_id = o.id, refunds WHERE refunds.id = o.id'
    fenced = fence(sql, dialect=dialect)
    back = unfence(fenced, dialect=dialect)
    alias = " " if dialect == "oracle" else " AS "
    assert back == (f"SELECT o.id FROM orders{alias}o LEFT JOIN items{alias}i ON i.order_id = o.id, "
                    f"refunds{alias}refunds WHERE refunds.id = o.id")
    assert sqlglot.parse_one(back, read=dialect) == sqlglot.parse_one(
        sql.replace("refunds WHERE", f"refunds{alias}refunds WHERE"), read=dialect)
    assert unfence(sql, dialect=dialect) == sql


def test_from_superset_reads_a_made_dataset_as_its_join(superset_dialect_as):
    for dialect in ("postgres", "oracle"):
        superset_dialect_as(dialect)
        planned = 'SELECT "c"."amount" AS "amount" FROM "claim" "c" LEFT JOIN "policy" "p" ON "c"."pid" = "p"."pid"'
        assert "ROWNUM" in made_dataset_sql(planned) or "OFFSET 0" in made_dataset_sql(planned)
        held = from_superset(made_dataset_sql(planned))
        assert "OFFSET" not in held and "ROWNUM" not in held
        assert sqlglot.parse_one(held, read=dialect).find(sqlglot.exp.Subquery) is None


@pytest.mark.parametrize("measure", ["SUM(premium)", "AVG(premium)", "SUM(amount)", "COUNT(*)"])
def test_the_deciders_read_a_made_dataset_held_fenced_as_its_join(measure):
    """A measure over a virtual dataset a build made, read from the SQL Superset holds (`from_superset`, as the
    planner and the measure actions read one), is decided as over the join itself: the fan-out guard sees policy's rows
    repeated by the join and refuses a sum of its premium, as over the SQL the build decided, and approves the same
    measures."""
    from mnemiq.superset.history import decide_statement
    from tests.test_superset_planner import GRANTS, KEYED, _adapter as planner_adapter, _tools as planner_tools

    picked = ('"claim"."claim_id" AS "claim_id", "claim"."amount" AS "amount", "policy"."premium" AS "premium", '
              '"policy"."policy_id" AS "policy_id"')
    decided = f'SELECT {picked} FROM claim LEFT JOIN policy ON "claim"."policy_id" = "policy"."policy_id"'
    adapter = planner_adapter(planner_tools())
    verdicts = []
    for source in (decided, from_superset(made_dataset_sql(decided))):
        verdict = decide_statement(f'SELECT {measure} AS x FROM ({source}) AS "virtual_table"', adapter=adapter,
                                   snapshot=KEYED, grants=GRANTS, guard_fanout=True)
        verdicts.append(getattr(getattr(verdict, "code", None), "value", "approved"))
    assert verdicts[0] == verdicts[1] == ("fan_out" if "premium" in measure else "approved"), verdicts


# ---------------------------------------------------------------- each statement the adapter sends


def test_a_read_is_fenced_where_a_rule_applies_and_nowhere_else():
    adapter = _adapter(Superset({"orders": True, "items": False}))
    adapter.execute_arrow(JOINED)
    assert _sent(adapter) == [JOINED_ORDERS_FENCED]
    # One `table_rules` call for the statement, naming each table it reads.
    assert _asked(adapter) == [{"database_id": 7, "schema": "sales", "tables": ["orders", "items"]}]


def test_a_statement_no_rule_applies_to_is_sent_as_written():
    adapter = _adapter(Superset({}))
    adapter.execute_arrow(JOINED)
    assert _sent(adapter) == [JOINED]
    assert [call.tool for call in adapter.client.calls] == [TABLE_RULES, TOOL_PREFIX + "tables_read", "execute_sql",
                                                            "execute_sql"]


@pytest.mark.parametrize("rules", [
    SupersetToolError("Internal error in table_rules: An unexpected error occurred"),
    {"tables": []}, {"refused": "request"}, {"not_found": "database"},
    {"tables": [{"table": "orders", "applies": "yes"}, {"table": "items", "applies": False}]}])
@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
def test_every_read_is_fenced_where_mnemiq_cannot_tell(rules, dialect, superset_dialect_as):
    """No answer mnemiq can read from the extension's `table_rules` (a failure of the tool, or an answer mnemiq cannot
    read) is mnemiq not able to tell, so every read is fenced, and on either dialect the statement is run only where
    Superset's dry run puts each read under a rule: run where it does, refused where it would run a read bare. A
    failure of the tool fails its probe too, and nothing is run."""
    superset_dialect_as(dialect)
    fenced = JOINED_FENCED if dialect == "postgres" else JOINED_FENCED.replace(
        "OFFSET 0) AS", "WHERE ROWNUM > 0)")
    for wraps in (True, False):
        adapter = _adapter(Superset(rules=rules, wraps=wraps), dialect=dialect)
        adapter.mark_bound((7, "svc", "SALES"))
        if isinstance(rules, Exception):
            with pytest.raises(SupersetToolError):
                adapter.execute_arrow(JOINED)
            assert _sent(adapter) == []
            continue
        if wraps:
            adapter.execute_arrow(JOINED)
            assert _sent(adapter) == [fenced]
        else:
            with pytest.raises(SupersetQueryFailed, match="could not tell whether one applies to orders"):
                adapter.execute_arrow(JOINED)
            assert _sent(adapter) == []
        dry = [call.request["sql"] for call in adapter.client.calls if call.request.get("dry_run")]
        assert dry == [fenced]
        assert len([request for request in _asked(adapter) if request]) == 1


def test_superset_not_answering_table_rules_is_not_read_as_cannot_tell():
    adapter = _adapter(Superset(rules=SupersetUnavailable("no answer")))
    with pytest.raises(SupersetUnavailable):
        adapter.execute_arrow(JOINED)
    assert _sent(adapter) == []


def test_a_request_asks_once_for_each_table():
    """The proof and the run read the same tables: one `table_rules` call serves both. A later statement asks only for
    a table no statement of the request read, and is fenced by what each answer said."""
    adapter = _adapter(Superset({"orders": True, "payments": True}, answer={**ROWS, "rows": []}))
    adapter.validate(JOINED)
    adapter.execute_arrow(JOINED)
    adapter.execute_arrow("SELECT o.id, p.amount FROM orders o JOIN payments p ON p.order_id = o.id")
    assert _asked(adapter) == [{"database_id": 7, "schema": "sales", "tables": ["orders", "items"]},
                               {"database_id": 7, "schema": "sales", "tables": ["payments"]}]
    assert _sent(adapter) == [f"SELECT * FROM ({JOINED_ORDERS_FENCED}) AS mnemiq_probe WHERE 1 = 0",
                              JOINED_ORDERS_FENCED,
                              "SELECT o.id, p.amount FROM (SELECT * FROM orders OFFSET 0) AS o JOIN (SELECT * FROM "
                              "payments OFFSET 0) AS p ON p.order_id = o.id"]


def test_one_name_in_two_schemas_is_two_tables_to_the_request():
    """`orders` in the adapter's schema and `archive.orders` are told apart in the request's answers: each asked in
    its own schema, and each statement fenced by its own table's answer, whichever was asked first."""
    applies = {("sales", "orders"): True, ("archive", "orders"): False}

    def answering(request):
        if "tables" in request and "sql" not in request:
            return {"tables": [{"table": name, "applies": applies[(request["schema"], name)]}
                               for name in request["tables"]]}
        return Superset({"orders": True})(request)  # its dry run wraps each read; one with no rule is read under one

    for order in ((0, 1), (1, 0)):
        adapter = SupersetSqlAdapter(RecordingClient(answering), database_id=7, schema="sales")
        statements = ["SELECT o.id FROM orders o", "SELECT a.id FROM archive.orders a"]
        for index in order:
            adapter.execute_arrow(statements[index])
        sent = dict(zip(order, _sent(adapter), strict=True))
        assert sent == {0: "SELECT o.id FROM (SELECT * FROM orders OFFSET 0) AS o",
                        1: "SELECT a.id FROM archive.orders a"}, (order, sent)
        assert sorted(request["schema"] for request in _asked(adapter)) == ["archive", "sales"]


def test_a_table_mnemiq_could_not_tell_of_is_not_asked_again_in_the_request():
    """An answer mnemiq cannot read is kept for the request as one: the next statement is fenced by it, and asks
    nothing again."""
    adapter = _adapter(Superset(rules={"tables": []}, wraps=True))
    adapter.execute_arrow(JOINED)
    adapter.execute_arrow(JOINED)
    assert len([request for request in _asked(adapter) if request]) == 1  # and the tool's probe, once
    assert _sent(adapter) == [JOINED_FENCED, JOINED_FENCED]


def test_a_new_request_asks_again():
    superset = Superset({"orders": True})
    first, second = _adapter(superset), _adapter(superset)
    first.execute_arrow(JOINED)
    second.execute_arrow(JOINED)
    assert len(_asked(first)) == len(_asked(second)) == 1


def test_on_oracle_a_request_asks_once_and_probes_the_tool_once(superset_oracle):
    """On Oracle each statement is held to the request's answers too: one `table_rules` call for the request's
    statements, and where it cannot tell (which on Oracle refuses the statement), one ask whether Superset offers the
    tool at all."""
    probes: list[dict] = []
    superset = Superset(rules={"tables": []})

    def answering(request):
        if request == {}:
            probes.append(request)
            return {"refused": "request"}
        return superset(request)

    adapter = SupersetSqlAdapter(RecordingClient(answering), database_id=7, schema="sales", dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    for _ in range(2):
        with pytest.raises(SupersetQueryFailed, match="could not tell whether one applies to orders"):
            adapter.execute_arrow("SELECT o.id FROM orders o")
    assert len([request for request in _asked(adapter) if request]) == 1 and probes == [{}]
    dry = [call.request["sql"] for call in adapter.client.calls if call.request.get("dry_run")]
    assert dry == ["SELECT o.id FROM (SELECT * FROM orders WHERE ROWNUM > 0) o"] * 2 and _sent(adapter) == []


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
def test_a_caller_not_permitted_table_rules_ends_the_request(dialect, superset_dialect_as, monkeypatch, caplog):
    """Every statement is held to `table_rules`, on either dialect: a caller it is refused to for their roles or scopes
    (a scoped key without superset:dataset:read, say) cannot tell, and the request's probe of the tool
    (`require_table_rules`) is refused the same way, so the request ends there and nothing is sent, failing closed;
    that is logged once for the process."""
    import mnemiq.superset.extension as extension
    from mnemiq.superset.client import SupersetPermissionDenied

    superset_dialect_as(dialect)
    monkeypatch.setattr(extension, "_LOGGED_ONCE", set())
    denied = SupersetPermissionDenied("Superset's roles for this user do not permit table_rules", detail="denied")
    for _ in range(2):
        adapter = _adapter(Superset(rules=denied), dialect=dialect)
        adapter.mark_bound((7, "svc", "SALES"))
        with pytest.raises(SupersetPermissionDenied):
            adapter.execute_arrow("SELECT o.id FROM orders o")
        assert [call.tool for call in adapter.client.calls if call.tool == "execute_sql"] == []
        assert isinstance(adapter.terminal_refusal, SupersetPermissionDenied)
    assert caplog.text.count("superset:dataset:read") == 1


def test_any_other_refusal_of_table_rules_still_ends_the_request():
    from mnemiq.superset.client import SupersetRefusedCaller

    adapter = _adapter(Superset(rules=SupersetRefusedCaller("no such user", detail="x")))
    with pytest.raises(SupersetRefusedCaller):
        adapter.execute_arrow(JOINED)
    assert _sent(adapter) == []


def test_the_service_key_is_documented_with_the_scope_table_rules_needs():
    from pathlib import Path

    docs = (Path(__file__).resolve().parents[1] / "docs" / "superset.md").read_text()
    step = docs[docs.index("2. **Create an API key for it**"):docs.index("3. **Write the key")]
    assert all(scope in step for scope in ("superset:sqllab:write", "superset:database:read",
                                           "superset:dataset:read")), step


def test_the_table_rules_method_asks_again_for_a_table_mnemiq_could_not_tell_of():
    """The method a build's plan check asks keeps its own reading: None is asked again, an answer is not."""
    answers = [{"tables": []}, {"tables": [{"table": "orders", "applies": False}]}]
    adapter = _adapter(Superset(rules=None))
    adapter.client = RecordingClient(lambda request: answers.pop(0) if "tables" in request else Superset()(request))
    assert adapter.table_rules(["orders"]) == {"orders": None}
    assert adapter.table_rules(["orders"]) == {"orders": False}
    assert adapter.table_rules(["orders"]) == {"orders": False}
    assert len(_asked(adapter)) == 2
    adapter.execute_arrow("SELECT o.id FROM orders o")
    assert len(_asked(adapter)) == 2 and _sent(adapter) == ["SELECT o.id FROM orders o"]


def test_without_the_tool_on_postgresql_the_request_ends_and_the_log_says_so_once(monkeypatch, caplog):
    """A Superset whose extension does not offer `table_rules` (one older than 0.3.0) ends each request on PostgreSQL
    too, as an extension too old (`ExtensionOutdated`), with nothing run, and is logged once for the process, not per
    statement."""
    import mnemiq.superset.extension as extension
    from mnemiq.superset.extension import ExtensionOutdated

    monkeypatch.setattr(extension, "_LOGGED_ONCE", set())
    masked = SupersetToolError("masked", detail=f"Error: Internal error in {TABLE_RULES}: An unexpected error "
                                                "occurred. Error ID: 1.")

    def older(request):
        return {"datasets": []} if request == {"dataset_ids": []} else Superset(rules=masked)(request)

    for statement in (JOINED, "SELECT p.id FROM payments p", "SELECT s.id FROM shops s"):
        adapter = SupersetSqlAdapter(RecordingClient(older), database_id=7, schema="sales", dialect="postgres")
        with pytest.raises(ExtensionOutdated):
            adapter.execute_arrow(statement)
        assert _sent(adapter) == [] and isinstance(adapter.terminal_refusal, ExtensionOutdated)
    said = [record for record in caplog.records if "table_rules" in record.getMessage()]
    assert len(said) == 1 and "logged once" in said[0].getMessage(), [r.getMessage() for r in said]


def test_on_oracle_the_fenced_statement_is_the_one_checked_and_sent(superset_oracle):
    """On Oracle the statement is held to Superset's dry run as before, fenced, and the one `table_rules` answer serves
    both the fence and the check."""
    adapter = _adapter(Superset({"orders": True, "items": True}), dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    adapter.execute_arrow('SELECT o.id FROM orders o JOIN items i ON i.order_id = o.id')
    assert _sent(adapter) == ['SELECT o.id FROM (SELECT * FROM orders WHERE ROWNUM > 0) o '
                              'JOIN (SELECT * FROM items WHERE ROWNUM > 0) i ON i.order_id = o.id']
    assert len(_asked(adapter)) == 1
    dry = [call.request["sql"] for call in adapter.client.calls if call.request.get("dry_run")]
    assert dry == _sent(adapter)


# ---------------------------------------------------------------- the error, class only where a read was fenced

# A database's error as Superset words it, quoting a value of a row.
SAID_PG = 'postgresql error: invalid input syntax for type integer: "abc"'
SAID_ORACLE = 'oracle error: ORA-01722: unable to convert string value containing "abc" to a number'


def test_a_ruled_statements_error_reaches_the_model_as_its_class_only_on_postgresql(caplog):
    adapter = _adapter(Superset({"orders": True}, answer=_failed(SAID_PG)))
    with pytest.raises(ExecutionError) as caught:
        run(adapter, JOINED)
    assert caught.value.source_detail == "The source's message is not shown."
    assert "abc" not in caught.value.repair_text
    assert '"abc"' in caplog.text  # the operator's log keeps the whole text


def test_a_ruled_statements_error_reaches_the_model_as_its_class_only_on_oracle(superset_oracle):
    adapter = _adapter(Superset({"orders": True}, answer=_failed(SAID_ORACLE)), dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    with pytest.raises(ExecutionError) as caught:
        run(adapter, "SELECT o.id FROM orders o WHERE CAST(o.note AS INTEGER) > 0")
    assert caught.value.source_detail == "Error class: ORA-01722. The rest of the source's message is not shown."


def test_on_oracle_the_dry_runs_error_is_class_only_too(superset_oracle):
    """Every statement is dry-run first on Oracle; under a rule that dry run's error reaches the model as its class."""
    adapter = _adapter(Superset({"orders": True}, dry=_failed(SAID_ORACLE)), dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    with pytest.raises(ExecutionError) as caught:
        run(adapter, "SELECT o.id FROM orders o WHERE CAST(o.note AS INTEGER) > 0")
    assert caught.value.source_detail == "Error class: ORA-01722. The rest of the source's message is not shown."
    assert _sent(adapter) == []


@pytest.mark.parametrize("dialect", ["postgres", "oracle"])
def test_a_statement_that_reads_a_ruled_table_through_its_own_fence_gets_the_class_only(dialect, request):
    """A statement the model wrote with the fence already in place gets its error as the class only: the rule applies
    to the table it reads, whoever wrote the fence. On PostgreSQL it is sent as written; on Oracle the table inside
    is named with an alias as Superset names it (`names.for_superset`), so mnemiq's own fence goes around it too."""
    if dialect == "oracle":
        request.getfixturevalue("superset_oracle")
        written, said = ("SELECT o.id FROM (SELECT * FROM orders WHERE ROWNUM > 0) o WHERE CAST(o.note AS INTEGER) > 0",
                         SAID_ORACLE)
    else:
        written, said = "SELECT o.id FROM (SELECT * FROM orders OFFSET 0) AS o WHERE CAST(o.note AS INTEGER) > 0", SAID_PG
    adapter = _adapter(Superset({"orders": True}, answer=_failed(said)), dialect=dialect)
    adapter.mark_bound((7, "svc", "SALES"))
    with pytest.raises(SupersetQueryFailed) as caught:
        adapter.execute_arrow(written)
    assert _sent(adapter) == [written] if dialect == "postgres" else len(_sent(adapter)) == 1
    assert "abc" not in str(caught.value) and "not shown" in str(caught.value)


def test_a_failed_statement_on_a_table_told_no_rule_asks_again_before_its_text_is_chosen():
    """The request was told no rule applies to orders and items, and a rule on orders took effect since: the statement
    is still sent as the request's answers say (no fence), but its error reaches the model as its class only, once
    `table_rules` asked afresh says a rule now applies."""
    superset = Superset({"orders": False, "items": False})
    adapter = _adapter(superset)
    adapter.execute_arrow(JOINED)
    superset.applies, superset.answer = {"orders": True, "items": False}, _failed(SAID_PG)
    with pytest.raises(ExecutionError) as caught:
        run(adapter, JOINED)
    assert caught.value.source_detail == "The source's message is not shown."
    assert _sent(adapter) == [JOINED, JOINED]
    assert [request["tables"] for request in _asked(adapter)] == [["orders", "items"], ["orders", "items"]]


def test_a_rule_a_failure_finds_is_kept_for_the_requests_later_statements():
    """The fresh answer a failed statement got replaces what the request was told: its next statement reads orders
    through the fence, and asks nothing again."""
    superset = Superset({"orders": False, "items": False})
    adapter = _adapter(superset)
    adapter.execute_arrow(JOINED)
    superset.applies, superset.answer = {"orders": True, "items": False}, _failed(SAID_PG)
    with pytest.raises(SupersetQueryFailed):
        adapter.execute_arrow(JOINED)
    superset.answer = ROWS
    adapter.execute_arrow(JOINED)
    assert _sent(adapter) == [JOINED, JOINED, JOINED_ORDERS_FENCED]
    assert len(_asked(adapter)) == 2


def test_a_failed_statement_no_rule_applies_to_still_keeps_the_databases_words():
    superset = Superset({"orders": False})
    adapter = _adapter(superset)
    adapter.execute_arrow(JOINED)
    superset.answer = _failed(SAID_PG)
    with pytest.raises(ExecutionError) as caught:
        run(adapter, JOINED)
    assert caught.value.source_detail == SAID_PG
    assert len(_asked(adapter)) == 2  # asked afresh, and still no rule


@pytest.mark.parametrize("fresh", [{"tables": []}, SupersetUnavailable("no answer"),
                                   SupersetRefusedCaller("no user", detail="x")])
def test_a_failed_statement_whose_fresh_answer_cannot_be_had_gets_the_class_only(fresh):
    superset = Superset({"orders": False})
    adapter = _adapter(superset)
    adapter.execute_arrow(JOINED)
    superset.rules, superset.answer = fresh, _failed(SAID_PG)
    with pytest.raises(ExecutionError) as caught:
        run(adapter, JOINED)
    assert caught.value.source_detail == "The source's message is not shown."


def test_a_statement_no_rule_applies_to_keeps_the_databases_words():
    adapter = _adapter(Superset({}, answer=_failed(SAID_PG)))
    with pytest.raises(ExecutionError) as caught:
        run(adapter, JOINED)
    assert caught.value.source_detail == SAID_PG


def test_the_proofs_error_is_class_only_too():
    adapter = _adapter(Superset(rules={"tables": []}, answer=_failed(SAID_PG), wraps=True))
    with pytest.raises(SupersetQueryFailed) as caught:
        adapter.validate(JOINED)
    assert str(caught.value) == "The source's message is not shown."


def test_oracles_two_columns_of_one_name_still_reads_under_a_rule(superset_oracle):
    """The proof's `SELECT *` refused as ORA-00918 is asked again selecting a constant, the class read as the code."""
    answers = [_failed("oracle error: ORA-00918: column ambiguously defined"), {**ROWS, "rows": []}]
    superset = Superset({"orders": True})
    superset.answer = None

    def answering(request):
        if "timeout" in request and "sql" in request and not request.get("dry_run"):
            return answers.pop(0)
        return superset(request)

    adapter = SupersetSqlAdapter(RecordingClient(answering), database_id=7, schema="sales", dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    adapter.validate("SELECT p.id, c.id FROM orders p JOIN orders c ON c.id = p.id")
    assert _sent(adapter)[-1].startswith("SELECT 1 FROM (")


# ---------------------------------------------------------------- virtual datasets a build makes

PLANNED = 'SELECT "c"."amount" AS "amount" FROM "claim" AS "c" LEFT JOIN "policy" ON "c"."pid" = "policy"."pid"'


PLANNED_FENCED = ('SELECT "c"."amount" AS "amount" FROM (SELECT * FROM "claim" OFFSET 0) AS "c" LEFT JOIN '
                  '(SELECT * FROM "policy" OFFSET 0) AS "policy" ON "c"."pid" = "policy"."pid"')


def test_a_made_virtual_datasets_sql_reads_every_table_through_the_fence():
    assert made_dataset_sql(PLANNED) == PLANNED_FENCED


def test_the_builder_makes_a_virtual_dataset_fenced(monkeypatch):
    import mnemiq.superset.builder as builder

    sent: list[dict] = []
    monkeypatch.setattr(builder, "_created", lambda run, tool, request, **more: sent.append(request) or 21)
    resolved: list[str] = []
    adapter = SimpleNamespace(database_id=7, schema="public", confirm_sent=lambda sql, **more: None,
                              confirm_resolves=lambda sql, **more: resolved.append(sql))
    joined = PlannedDataset(key="dataset_1", placeholder=-1, join='"claim" AS "c" LEFT JOIN "policy" ON 1 = 1',
                            sql=PLANNED, name="mnemiq_dataset_1:claim_policy")
    build = SimpleNamespace(build_id=str(uuid.uuid4()), dashboard_id=3)
    client = SimpleNamespace(call=lambda tool, request: {"id": 21, "is_virtual": True, "sql": sent[0]["sql"]})
    builder._run_dataset(SimpleNamespace(build=build, plan=BuildPlan(charts=(), measures=(), datasets=(joined,)),
                                         key="dataset_1", adapter=adapter, renew=lambda: None, client=client))
    assert sent[0]["sql"] == PLANNED_FENCED and resolved == [PLANNED_FENCED]


def _dataset_step(monkeypatch, held, answers: list):
    """The dataset step of PLANNED's virtual dataset, its create answering 21 (made, or found by its marker), Superset
    then holding `held` for it (an answer of `get_dataset_info` in place of SQL), each `set_dataset_sql` answered in turn
    from `answers` (an exception raised)."""
    import mnemiq.superset.builder as builder

    calls: list[dict] = []
    monkeypatch.setattr(builder, "_created", lambda run, tool, request, **more: calls.append(request) or 21)

    def extension(base, request):
        calls.append({"tool": base, **request})
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def call(tool, request):
        return held if isinstance(held, dict) else {"id": 21, "is_virtual": True, "sql": held}

    joined = PlannedDataset(key="dataset_1", placeholder=-1, join='"claim" AS "c" LEFT JOIN "policy" ON 1 = 1',
                            sql=PLANNED, name="mnemiq_dataset_1:claim_policy")
    adapter = SimpleNamespace(database_id=7, schema="public", confirm_sent=lambda sql, **more: None,
                              confirm_resolves=lambda sql, **more: None)
    run = SimpleNamespace(build=SimpleNamespace(build_id=EARLIER, dashboard_id=3),
                          plan=BuildPlan(charts=(), measures=(), datasets=(joined,)), key="dataset_1",
                          adapter=adapter, renew=lambda: None, client=SimpleNamespace(call=call), extension=extension)
    return builder, run, calls


def test_a_dataset_step_whose_dataset_holds_the_fenced_sql_is_done(monkeypatch):
    builder, run, calls = _dataset_step(monkeypatch, PLANNED_FENCED, [])
    assert builder._run_dataset(run).object_id == 21
    assert [call.get("tool") for call in calls] == [None]  # the create alone


def test_a_dataset_step_that_finds_its_dataset_unfenced_rewrites_it(monkeypatch):
    """A create sent again after its first answer was lost, by a build before the fence: Superset holds the SQL that
    build sent, which is rewritten as the dashboard step rewrites one, for this step's own marker."""
    builder, run, calls = _dataset_step(monkeypatch, PLANNED, [{"ok": True}])
    assert builder._run_dataset(run).object_id == 21
    [_, rewrite] = calls
    assert rewrite == {"tool": "set_dataset_sql", "dataset_id": 21, "dashboard_id": 3, "expected_sql": PLANNED,
                       "sql": PLANNED_FENCED, "marker": format_marker(EARLIER, "dataset_1", 3)}


@pytest.mark.parametrize("answer", [{"changed": True}, SupersetToolError(
    "masked", detail=f"Error: Internal error in {TOOL_PREFIX}set_dataset_sql: An unexpected error occurred.")])
def test_a_dataset_step_whose_unfenced_dataset_cannot_be_rewritten_is_done_and_logged(monkeypatch, caplog, answer):
    builder, run, _ = _dataset_step(monkeypatch, PLANNED, [answer])
    assert builder._run_dataset(run).object_id == 21
    assert "found by this step's marker, was left as built" in caplog.text


def test_on_oracle_a_dataset_oracle_cannot_resolve_is_not_made(monkeypatch, caplog):
    """The made dataset's fenced SQL, run keeping no row after Superset's dry run, fails (ORA-00904, a column kept
    INVISIBLE): the step fails as a statement refused, and nothing is created."""
    builder, run, calls = _dataset_step(monkeypatch, PLANNED_FENCED, [])
    resolved: list[str] = []

    def resolves(sql, **more):
        resolved.append(sql)
        raise SupersetQueryFailed("Error class: ORA-00904. The rest of the source's message is not shown.")

    run.adapter.confirm_resolves = resolves
    with pytest.raises(builder._Stop) as stopped:
        builder._run_dataset(run)
    assert stopped.value.reason == "statement_refused" and calls == [] and resolved == [PLANNED_FENCED]


def test_on_oracle_a_dataset_check_that_did_not_reach_oracle_leaves_the_step_for_the_next_request(monkeypatch):
    """The zero-row check met a closed connection (DPY-4011): nothing is created, and the step is left for the next
    request (Superset not answering), never failed as SQL Superset refused."""
    builder, run, calls = _dataset_step(monkeypatch, PLANNED_FENCED, [])

    def unreached(sql, **more):
        raise SupersetUnavailable("Oracle was not reached for a check of a dataset's SQL", detail="DPY-4011")

    run.adapter.confirm_resolves = unreached
    with pytest.raises(SupersetUnavailable):
        builder._run_dataset(run)
    assert calls == []


def test_a_dataset_step_whose_dataset_holds_other_sql_stops(monkeypatch):
    builder, run, calls = _dataset_step(monkeypatch, PLANNED + " WHERE 1 = 1", [])
    with pytest.raises(builder._Stop) as stopped:
        builder._run_dataset(run)
    assert stopped.value.reason == "not_made" and not isinstance(stopped.value, builder._Unsure)
    assert len(calls) == 1


def test_a_dataset_step_whose_dataset_cannot_be_read_is_left_for_the_next_request(monkeypatch):
    builder, run, _ = _dataset_step(monkeypatch, {"error": "no", "error_type": "x"}, [])
    with pytest.raises(builder._Unsure) as unsure:
        builder._run_dataset(run)
    assert unsure.value.reason == "unreadable"


# ---------------------------------------------------------------- earlier builds' virtual datasets, when touched

EARLIER = str(uuid.uuid4())


def _touching(made: list, answers: list, *, build_id: str | None = None, held: dict | None = None):
    """The dashboard step of a build onto dashboard 12, the build store recording `made`, each `set_dataset_sql`
    answered in turn from `answers` (an exception raised), and Superset holding for each dataset the SQL `held` gives
    it (an answer of `get_dataset_info` in place of one), else the SQL its build sent. `run.read` records each dataset
    read, `run.dry` each SQL held to Superset's dry run."""
    import mnemiq.superset.builder as builder

    calls: list[tuple[str, dict]] = []
    held = held or {}

    def extension(base, request):
        calls.append((base, request))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def call(tool, request):
        assert tool == "get_dataset_info", tool
        run.read.append(request["identifier"])
        found = held.get(request["identifier"])
        if isinstance(found, dict):
            return found
        sent = next(dataset.sql for dataset in made if dataset.dataset_id == request["identifier"])
        return {"id": request["identifier"], "is_virtual": True, "sql": found or sent}

    store = SimpleNamespace(made_virtual_datasets=lambda tenant, dashboard_id: [
        dataset for dataset in made if (tenant, dashboard_id) == ("acme", 12)])
    run = SimpleNamespace(store=store, build=SimpleNamespace(tenant_id="acme", build_id=build_id or str(uuid.uuid4())),
                          renew=lambda: None, extension=extension, client=SimpleNamespace(call=call), read=[], dry=[],
                          resolved=[])
    run.adapter = SimpleNamespace(confirm_sent=lambda sql, **more: run.dry.append(sql),
                                  confirm_resolves=lambda sql, **more: run.resolved.append(sql))
    return builder, run, calls


def test_a_build_onto_a_dashboard_rewrites_the_virtual_datasets_earlier_builds_made():
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [{"ok": True}])
    builder._fence_made_datasets(run, 12)
    assert run.read == [41] and run.dry == [PLANNED_FENCED]
    assert calls == [("set_dataset_sql", {"dataset_id": 41, "dashboard_id": 12,
                                          "marker": format_marker(EARLIER, "dataset_1", 12),
                                          "expected_sql": PLANNED, "sql": PLANNED_FENCED})]


def test_the_build_leaves_its_own_and_already_fenced_datasets_alone():
    mine = str(uuid.uuid4())
    builder, run, calls = _touching([made(mine, "dataset_1", 41, PLANNED),
                                     made(EARLIER, "dataset_2", 42, PLANNED_FENCED)], [],
                                    build_id=mine)
    builder._fence_made_datasets(run, 12)
    assert calls == []


@pytest.mark.parametrize("answer", [{"changed": True}, {"not_editor": True, "editors": ["someone"]},
                                    {"not_found": "dataset"}, {"refused": "no_marker"}, {"refused": "physical"},
                                    {"refused": "invalid"}, {"failed": True}, {"refused": "request", "field": "sql"}])
def test_a_dataset_the_build_may_not_rewrite_is_left_as_built(answer, caplog):
    """Whatever the extension answers but done or busy, the dataset is left as it was built, logged, and the step
    goes on to the next one."""
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED),
                                     made(EARLIER, "dataset_2", 42, PLANNED)], [answer, {"ok": True}])
    builder._fence_made_datasets(run, 12)
    assert [request["dataset_id"] for _, request in calls] == [41, 42]
    assert "the dataset 41, made by an earlier build, was left as built" in caplog.text


def test_a_dataset_superset_holds_fenced_already_is_not_asked_about(caplog):
    """The SQL Superset holds is read first: a dataset holding it fenced is neither dry-run nor rewritten, and is
    not logged as one left as built."""
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [], held={41: PLANNED_FENCED})
    builder._fence_made_datasets(run, 12)
    assert run.read == [41] and run.dry == [] and calls == []
    assert "left as built" not in caplog.text


def test_a_dataset_holding_other_sql_is_left_as_built_without_asking(caplog):
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [],
                                    held={41: PLANNED + " WHERE 1 = 1"})
    builder._fence_made_datasets(run, 12)
    assert run.dry == [] and calls == []
    assert "Superset holds SQL other than the build sent" in caplog.text


def test_a_dataset_whose_sql_cannot_be_read_is_left_to_the_extensions_check():
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [{"ok": True}],
                                    held={41: {"error": "no access", "error_type": "x"}})
    builder._fence_made_datasets(run, 12)
    assert run.dry == [PLANNED_FENCED] and [request["expected_sql"] for _, request in calls] == [PLANNED]


def test_an_extension_without_set_dataset_sql_leaves_them_all_as_built(caplog):
    """Extension 0.3.0: the first rewrite meets a Superset that does not offer the tool; that dataset and every one
    after it are left as built, logged once, and the step carries on."""
    masked = SupersetToolError("masked", detail=f"Error: Internal error in {TOOL_PREFIX}set_dataset_sql: An "
                                                "unexpected error occurred. Error ID: 1.")
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED),
                                     made(EARLIER, "dataset_2", 42, PLANNED)], [masked])
    builder._fence_made_datasets(run, 12)
    assert [request["dataset_id"] for _, request in calls] == [41]
    assert caplog.text.count("does not offer set_dataset_sql") == 1


def test_any_other_failure_of_set_dataset_sql_is_raised():
    failure = SupersetToolError("boom", detail="Error: Internal error in something else")
    builder, run, _ = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [failure])
    with pytest.raises(SupersetToolError):
        builder._fence_made_datasets(run, 12)


def test_on_oracle_a_rewrite_is_run_under_a_filter_keeping_no_row_before_it_is_written():
    """The fenced SQL is held to Superset's dry run and then run as the builder keeping no row, in that order, before
    `set_dataset_sql`; SQL Oracle cannot resolve (ORA-00904, a column kept INVISIBLE) is not written: the dataset is
    left as built, logged, and the next one is rewritten."""
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED), made(EARLIER, "dataset_2", 42, PLANNED)],
                                    [{"ok": True}])
    failing = iter([SupersetQueryFailed("Error class: ORA-00904. The rest of the source's message is not shown.")])

    def resolves(sql, **more):
        run.resolved.append(sql)
        if (failure := next(failing, None)) is not None:
            raise failure

    run.adapter.confirm_resolves = resolves
    builder._fence_made_datasets(run, 12)
    assert run.dry == run.resolved == [PLANNED_FENCED, PLANNED_FENCED]
    assert [request["dataset_id"] for _, request in calls] == [42]


def test_on_oracle_a_rewrite_whose_check_did_not_reach_oracle_leaves_the_step_for_the_next_request():
    builder, run, calls = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [{"ok": True}])

    def unreached(sql, **more):
        raise SupersetUnavailable("Oracle was not reached for a check of a dataset's SQL", detail="ORA-12516")

    run.adapter.confirm_resolves = unreached
    with pytest.raises(SupersetUnavailable):
        builder._fence_made_datasets(run, 12)
    assert calls == []


def test_confirm_resolves_runs_the_sql_on_oracle_keeping_no_row(superset_oracle):
    superset = Superset({"orders": True}, answer=_failed("oracle error: ORA-00904: \"O\".\"NOTE\": invalid identifier"))
    adapter = _adapter(superset, dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    fenced = 'SELECT "O"."NOTE" FROM (SELECT * FROM orders WHERE ROWNUM > 0) "O"'
    with pytest.raises(SupersetQueryFailed) as caught:
        adapter.confirm_resolves(fenced)
    assert _sent(adapter) == [f"SELECT 1 FROM ({fenced}) mnemiq_probe WHERE 1 = 0"]
    assert str(caught.value) == "Error class: ORA-00904. The rest of the source's message is not shown."


@pytest.mark.parametrize("said", [
    # rc2's own text for a closed connection, as Superset sent it live: the driver's exception type before the code.
    "oracle error: (oracledb.exceptions.DatabaseError) DPY-4011: the database or network closed the connection",
    "oracle error: (oracledb.exceptions.DatabaseError) ORA-12516: TNS:listener could not find available handler with "
    "matching protocol stack",
    "oracle error: DPY-4011: the database or network closed the connection",
    "oracle error: ORA-12516: TNS:listener could not find available handler",
    "oracle error: ORA-03113: end-of-file on communication channel"])
def test_confirm_resolves_reads_a_connection_error_as_oracle_not_answering(superset_oracle, said):
    """A check that did not reach Oracle is not an answer about the SQL: Superset (and its source) not answering, for
    the caller to ask again, never a refusal of the SQL."""
    adapter = _adapter(Superset({"orders": True}, answer=_failed(said)), dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    with pytest.raises(SupersetUnavailable):
        adapter.confirm_resolves('SELECT "O"."ID" FROM (SELECT * FROM orders WHERE ROWNUM > 0) "O"')


@pytest.mark.parametrize("said", [
    'oracle error: (oracledb.exceptions.DatabaseError) ORA-00904: "O"."NOTE": invalid identifier',
    "oracle error: (oracledb.exceptions.DatabaseError) ORA-00942: table or view does not exist",
    "oracle error: (oracledb.exceptions.DatabaseError) ORA-00604: error occurred at recursive SQL level 1\n"
    "ORA-00942: table or view does not exist",
    "oracle error: ORA-00904: invalid identifier",
    # Another prefix is not the driver's: its code is not read.
    "oracle error: (sqlalchemy.exc.DatabaseError) DPY-4011: the database or network closed the connection"])
def test_confirm_resolves_reads_any_other_error_as_a_refusal_of_the_sql(superset_oracle, said):
    adapter = _adapter(Superset({"orders": True}, answer=_failed(said)), dialect="oracle")
    adapter.mark_bound((7, "svc", "SALES"))
    with pytest.raises(SupersetQueryFailed):
        adapter.confirm_resolves('SELECT "O"."ID" FROM (SELECT * FROM orders WHERE ROWNUM > 0) "O"')


def test_confirm_resolves_asks_nothing_on_postgresql():
    adapter = _adapter(Superset({"orders": True}))
    adapter.confirm_resolves(PLANNED_FENCED)
    assert adapter.client.calls == []


def test_a_busy_dataset_leaves_the_step_for_the_next_request():
    builder, run, _ = _touching([made(EARLIER, "dataset_1", 41, PLANNED)], [{"busy": True}])
    with pytest.raises(builder._Unsure):
        builder._fence_made_datasets(run, 12)


def test_the_existing_dashboards_step_rewrites_them(monkeypatch):
    """The step a build onto a dashboard begins with is where it rewrites them, once the dashboard is read."""
    import mnemiq.superset.builder as builder

    touched: list[int] = []
    monkeypatch.setattr(builder, "dashboard_editorship", lambda client, dashboard_id, **more: {"is_editor": True})
    monkeypatch.setattr(builder, "_held_to_the_dashboards_measures", lambda *args, **more: None)
    monkeypatch.setattr(builder, "_fence_made_datasets", lambda run, dashboard_id: touched.append(dashboard_id))
    run = SimpleNamespace(client=None, renew=lambda: None, plan=SimpleNamespace(charts=()),
                          extension=lambda base, request: {"dashboard_id": 12, "changed_on": "t", "position_json": ""})
    assert builder._existing_dashboard(run, 12).object_id == 12
    assert touched == [12]

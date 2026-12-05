"""Measures: what makes an expression one, how its number is shown, and that its statement meets the deciders every
ask-path statement meets. Run against `FakeSuperset` where the deciders need an adapter."""

from __future__ import annotations

import dataclasses
import re
import shlex
from pathlib import Path

import pytest
import sqlglot

from mnemiq.authz.grants import GrantSet
from mnemiq.config import Settings
from mnemiq.contract import Column, Snapshot
from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.client import DelegatedToken, SupersetMcp
from mnemiq.superset.measures import (
    Aggregation,
    Measure,
    MeasureApproved,
    MeasureKind,
    MeasureRefused,
    aggregates,
    check_measure,
    display_format,
    measure_statement,
    measure_value,
)
from mnemiq.sql.verdict import Refusal
from mnemiq.superset.history import run_decided, superset_history
from tests import test_superset_history as history_tests
from tests.superset_fake import FakeSuperset
from tests.superset_shared import CHANGED_OR_REFUSED_BY_RC2, KEPT_BY_RC2

EMPTY = {"success": True, "columns": [], "rows": []}
_PROBE = re.compile(r"AS mnemiq_probe WHERE 1 = 0$")
SNAPSHOT = Snapshot(version="v1", source_id="only", created_at="t", columns=[
    Column(id="policy.region", object_id="policy", name="region", data_type="VARCHAR"),
    Column(id="policy.premium", object_id="policy", name="premium", data_type="INTEGER"),
    Column(id="claim.amount", object_id="claim", name="amount", data_type="INTEGER"),
    # Profiled counts the fan-out guard reads: policy_id repeats in both fact tables.
    Column(id="fact_claim.policy_id", object_id="fact_claim", name="policy_id", row_count=30000, distinct_count=23322,
           null_count=0),
    Column(id="fact_claim.paid", object_id="fact_claim", name="paid", row_count=30000, distinct_count=29000,
           null_count=0),
    Column(id="fact_premium.policy_id", object_id="fact_premium", name="policy_id", row_count=125000,
           distinct_count=50000, null_count=0),
])
GRANTS = GrantSet(frozenset({"policy", "fact_claim", "fact_premium"}))


@pytest.fixture
def adapter():
    with FakeSuperset() as fake:
        fake.reply("execute_sql", lambda request, authorization: EMPTY)
        yield SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken("tok")), database_id=7, schema="public")


def _measure(**changes) -> Measure:
    fields = dict(name="total_premium", label="Total premium", expression="SUM(premium)", kind=MeasureKind.CURRENCY,
                  dataset_id=1, description="premium written", asked_by="u1", currency=None)
    return Measure(**{**fields, **changes})


def _check(adapter, measure: Measure, *, source: str = "policy", dimension_names=(), grants=GRANTS, guard=False):
    return check_measure(measure, source=source, dimension_names=dimension_names, adapter=adapter,
                         snapshot=SNAPSHOT, grants=grants, guard_fanout=guard)


def test_sum_aggregates():
    assert aggregates("SUM(x)") is Aggregation.AGGREGATES
    assert aggregates("COUNT(DISTINCT x) * 2") is Aggregation.AGGREGATES


def test_window_alone_is_row_level():
    assert aggregates("SUM(x) OVER ()") is Aggregation.ROW_LEVEL


def test_nested_aggregate_in_window_aggregates():
    assert aggregates("SUM(SUM(x)) OVER ()") is Aggregation.AGGREGATES


@pytest.mark.parametrize("expression, expected", [
    ("SUM(x) FILTER (WHERE y > 0) OVER ()", Aggregation.ROW_LEVEL),
    ("COUNT(*) FILTER (WHERE y > 0) OVER (PARTITION BY z)", Aggregation.ROW_LEVEL),
    ("SUM(x) FILTER (WHERE y > 0)", Aggregation.AGGREGATES),
    ("SUM(SUM(x) FILTER (WHERE y > 0)) OVER ()", Aggregation.AGGREGATES),
    ("FIRST_VALUE(x) IGNORE NULLS OVER ()", Aggregation.ROW_LEVEL),
])
def test_a_filtered_aggregate_under_a_window_is_row_level(expression, expected):
    assert aggregates(expression) is expected


def test_bare_column_is_row_level():
    assert aggregates("x") is Aggregation.ROW_LEVEL


def test_unmodelled_function_cannot_tell(adapter):
    assert aggregates("my_agg(x)") is Aggregation.CANNOT_TELL
    refused = _check(adapter, _measure(expression="my_agg(premium)"))
    assert isinstance(refused, MeasureRefused) and "cannot tell whether the function aggregates" in refused.reason


@pytest.mark.parametrize("expression", ["SUM(", "", "SUM(x), 1", "SUM(x) FROM t", "SUM(x); SELECT 1"])
def test_parse_error_cannot_tell(expression):
    assert aggregates(expression) is Aggregation.CANNOT_TELL


@pytest.mark.parametrize("field", ["label", "expression", "description"])
@pytest.mark.parametrize("marker", ["{{", "{%", "{#"])
def test_jinja_is_refused(adapter, field, marker):
    refused = _check(adapter, _measure(**{field: f"SUM(premium) {marker}" if field == "expression" else f"a {marker}"}))
    assert isinstance(refused, MeasureRefused) and marker in refused.reason


def test_label_with_jinja_is_refused(adapter):
    assert isinstance(_check(adapter, _measure(label="{{ x }}")), MeasureRefused)


def test_expression_with_jinja_is_refused(adapter):
    assert isinstance(_check(adapter, _measure(expression="SUM({{ x }})")), MeasureRefused)


def test_description_with_jinja_is_refused(adapter):
    assert isinstance(_check(adapter, _measure(description="{% if %}")), MeasureRefused)


@pytest.mark.parametrize("case", list(CHANGED_OR_REFUSED_BY_RC2))
def test_a_label_rc2_would_change_or_refuse_is_refused(adapter, case):
    """rc2 saves an SQL metric's label as other text, or refuses it (`ColumnRef.sanitize_label`), and the chart's
    format is then keyed by a label Superset does not show: refused, with a reason the model can act on."""
    refused = _check(adapter, _measure(label=CHANGED_OR_REFUSED_BY_RC2[case]))
    assert isinstance(refused, MeasureRefused), case
    assert "label" in refused.reason and refused.repairable


@pytest.mark.parametrize("label", KEPT_BY_RC2)
def test_a_label_rc2_keeps_is_approved(adapter, label):
    assert isinstance(_check(adapter, _measure(label=label)), MeasureApproved)


def test_label_colliding_with_a_dimension_is_refused(adapter):
    refused = _check(adapter, _measure(label="Region"), dimension_names=("region",))
    assert isinstance(refused, MeasureRefused) and "dimension" in refused.reason
    assert isinstance(_check(adapter, _measure(label="Region"), dimension_names=("state",)), MeasureApproved)


def test_display_formats():
    assert display_format(MeasureKind.CURRENCY, "USD") == (",.2f", {"symbol": "USD", "symbolPosition": "prefix"})
    assert display_format(MeasureKind.PERCENT, None) == (",.1%", None)
    assert display_format(MeasureKind.COUNT, None) == (",d", None)
    assert display_format(MeasureKind.NUMBER, None) == (",.2f", None)


def test_percent_never_carries_a_currency():
    assert display_format(MeasureKind.PERCENT, "USD") == (",.1%", None)
    assert display_format(MeasureKind.COUNT, "USD")[1] is None


def test_currency_must_be_iso(adapter):
    refused = _check(adapter, _measure(currency="$"))
    assert isinstance(refused, MeasureRefused) and "ISO 4217" in refused.reason
    assert isinstance(_check(adapter, _measure(currency="EUR")), MeasureApproved)


def test_the_setting_is_an_iso_code(monkeypatch):
    monkeypatch.setenv("MNEMIQ_SUPERSET_CURRENCY", "EUR")
    assert Settings().superset_currency == "EUR"
    monkeypatch.setenv("MNEMIQ_SUPERSET_CURRENCY", "$")
    with pytest.raises(ValueError):
        Settings()


def test_the_statement_names_its_dimensions_and_filters():
    sql = measure_statement(_measure(), "policy", ("region",), ("premium > 0",))
    assert sql == "SELECT region, SUM(premium) AS total_premium FROM policy WHERE (premium > 0) GROUP BY 1"


# A dimension given with its alias, as the value check gives the x-axis it groups by a time grain.
POSTGRES_MONTH = "DATE_TRUNC('month', \"order_date\")"
ORACLE_MONTH = "TRUNC(CAST(\"order_date\" AS DATE), 'MONTH')"


def test_an_aliased_dimension_is_selected_under_its_alias_and_grouped_by_position():
    """On PostgreSQL a dimension given with an alias is selected under it, and the statement groups by position, as it
    always has."""
    sql = measure_statement(_measure(), '"policy"', ((POSTGRES_MONTH, '"order_date"'), '"region"'))
    assert sql == (f'SELECT {POSTGRES_MONTH} AS "order_date", "region", SUM(premium) AS total_premium FROM "policy" '
                   "GROUP BY 1, 2")


def test_an_oracle_measure_statement_groups_by_expressions(superset_oracle):
    """Oracle before 23 refuses `GROUP BY 1`, and reads no select-list alias in a GROUP BY: on Oracle the statement
    groups by each dimension's own expression, an aliased one's without its alias, as Superset's query does."""
    sql = measure_statement(_measure(), "policy", ("region",), ("premium > 0",))
    assert sql == "SELECT region, SUM(premium) AS total_premium FROM policy WHERE (premium > 0) GROUP BY region"
    sql = measure_statement(_measure(), '"policy"', ((ORACLE_MONTH, '"order_date"'), '"region"'))
    assert sql == (f'SELECT {ORACLE_MONTH} AS "order_date", "region", SUM(premium) AS total_premium FROM "policy" '
                   f'GROUP BY {ORACLE_MONTH}, "region"')
    grouped = sqlglot.parse_one(sql, read="oracle").args["group"].expressions
    assert [node.sql(dialect="oracle") for node in grouped] == [ORACLE_MONTH, '"region"']
    assert not any(isinstance(node, sqlglot.exp.Literal) for node in grouped)
    assert measure_statement(_measure(), "policy") == "SELECT SUM(premium) AS total_premium FROM policy"


def test_check_measure_approves_a_granted_measure(adapter):
    assert isinstance(_check(adapter, _measure()), MeasureApproved)


def test_check_measure_runs_the_deciders(adapter):
    refused = _check(adapter, _measure(), grants=GrantSet(frozenset({"claim"})))
    assert isinstance(refused, MeasureRefused) and "unauthorized_table" in refused.reason
    fanout = _measure(expression="SUM(c.paid)")
    join = "fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id"
    refused = _check(adapter, fanout, source=join, guard=True)
    assert isinstance(refused, MeasureRefused) and "fan_out" in refused.reason
    assert isinstance(_check(adapter, fanout, source=join, guard=False), MeasureApproved)


CLAIM_TOO = GrantSet(frozenset({"policy", "claim"}))
# The test snapshot with a column that holds a time of day.
ISSUED = Snapshot(version="v1", source_id="only", created_at="t", columns=[
    *SNAPSHOT.columns, Column(id="policy.issued", object_id="policy", name="issued", data_type="TIMESTAMP")])


def test_an_approved_measure_is_sent_as_the_deciders_decided_it(adapter):
    """A measure is what Superset is sent, so the approved measure carries its expression as the deciders decided it:
    a name its subquery reads is qualified by the source they read it from, and the expression is the approved
    statement's own text. Its other parts are as written."""
    written = _measure(expression="MAX((SELECT max(amount) FROM claim))")
    checked = _check(adapter, written, grants=CLAIM_TOO)
    assert isinstance(checked, MeasureApproved), checked
    assert checked.measure == dataclasses.replace(written, expression="MAX((SELECT MAX(claim.amount) FROM claim))")
    assert checked.approved.target_sql.startswith(f"SELECT {checked.measure.expression} AS total_premium FROM policy ")


def test_a_name_a_subquery_reads_from_the_dataset_is_sent_qualified_by_it(adapter):
    """A subquery's name that the deciders read from the measure's dataset is sent qualified by the dataset, so
    Superset reads it there or nowhere, never from a nearer table that has or comes to have a column of that name."""
    checked = _check(adapter, _measure(expression="SUM(premium) + MAX((SELECT max(region) FROM claim))"),
                     grants=CLAIM_TOO)
    assert isinstance(checked, MeasureApproved), checked
    assert checked.measure.expression == "SUM(premium) + MAX((SELECT MAX(policy.region) FROM claim))"


@pytest.mark.parametrize("expression", ["SUM(premium)", "COUNT(DISTINCT region)", "SUM(premium) / NULLIF(COUNT(*), 0)",
                                        'SUM("premium")'])
def test_a_measure_the_deciders_read_as_written_is_sent_as_written(adapter, expression):
    checked = _check(adapter, _measure(expression=expression))
    assert isinstance(checked, MeasureApproved), checked
    assert checked.measure.expression == expression


@pytest.mark.parametrize("expression, decided", [
    ("COUNT(CASE WHEN issued <= '2026-01-31' THEN 1 END)", "COUNT(CASE WHEN issued < '2026-02-01' THEN 1 END)"),
    ("SUM(premium) FILTER (WHERE issued = '2026-01-31')",
     "SUM(premium) FILTER(WHERE (issued >= '2026-01-31' AND issued < '2026-02-01'))"),
])
def test_a_bare_date_is_sent_bounding_the_whole_day_as_the_deciders_read_it(adapter, expression, decided):
    """The deciders read a column holding a time of day compared with a bare date as that whole day, and the measure is
    sent so: its range ends before the next day, not at the day's midnight, so a chart of it counts what mnemiq's own
    answers and value check count. Written with the next day's start, it is sent as written."""
    checked = check_measure(_measure(expression=expression), source="policy", adapter=adapter, snapshot=ISSUED,
                            grants=GRANTS, guard_fanout=False)
    assert isinstance(checked, MeasureApproved), checked
    assert checked.measure.expression == decided and checked.approved.day_bounds == 1
    assert checked.approved.target_sql.startswith(f"SELECT {decided} AS total_premium FROM policy ")
    fixed = "COUNT(CASE WHEN issued >= '2026-01-31' AND issued < '2026-02-01' THEN 1 END)"
    checked = check_measure(_measure(expression=fixed), source="policy", adapter=adapter, snapshot=ISSUED,
                            grants=GRANTS, guard_fanout=False)
    assert isinstance(checked, MeasureApproved) and checked.measure.expression == fixed, checked


def test_a_measure_whose_dataset_the_deciders_read_otherwise_is_refused(adapter):
    """Superset runs a measure over its dataset as Superset reads it, so a statement the deciders approved over the
    dataset read otherwise (here a row filter of mnemiq's own, which Superset mode never sets) is not one to send."""
    filtered = GrantSet(frozenset({"policy"}), row_filters={"policy": "region = 'east'"})
    refused = _check(adapter, _measure(), grants=filtered)
    assert isinstance(refused, MeasureRefused) and not refused.repairable, refused
    assert "reads its dataset otherwise than Superset" in refused.reason


def test_an_approved_text_that_does_not_print_back_as_itself_is_refused():
    """Superset is sent the approved statement's own expression or nothing: an approved text whose expression does not
    print back as that text (here written with spaces no printer writes, standing for a printer that does not read
    back what it wrote) is refused, never sent as another text."""
    from mnemiq.sql.verdict import Approved
    from mnemiq.superset.measures import _as_decided

    sent = "SELECT SUM( premium ) AS total_premium FROM policy LIMIT 1000"
    refused = _as_decided(Approved(plan_sql=sent, target_sql=sent, asked_sql=sent, day_bounds=0), "policy",
                          "postgres")
    assert isinstance(refused, MeasureRefused) and "cannot write the expression it checked back" in refused.reason
    printed = "SELECT SUM(premium) AS total_premium FROM policy LIMIT 1000"
    assert _as_decided(Approved(plan_sql=printed, target_sql=printed, asked_sql=printed, day_bounds=0), "policy",
                       "postgres") == "SUM(premium)"


@pytest.mark.parametrize("expression", ["SUM(premium) /* note */", "/* note */ SUM(premium)", "SUM(premium) -- note",
                                        "SUM(premium /* note */)"])
def test_a_comment_is_refused_naming_it(adapter, expression):
    """Superset refuses comment syntax in an SQL metric, and the deciders would print a comment elsewhere or not at all:
    a measure holding one, wherever it stands, is refused, saying to remove it, never sent without it."""
    refused = _check(adapter, _measure(expression=expression))
    assert isinstance(refused, MeasureRefused) and refused.repairable, refused
    assert "remove the comment" in refused.reason


@pytest.mark.parametrize("expression, said", [
    ("SUM(CASE WHEN region = 'R&amp;D' THEN premium END)", "HTML entity"),
    ("SUM(CASE WHEN region = 'a;b' THEN premium END)", "holds ;"),
    ("SUM(CASE WHEN region = 'x--y' THEN premium END)", "holds -- or /* or */"),
    ("SUM(CASE WHEN region = 'a/*b' THEN premium END)", "holds -- or /* or */"),
    ("SUM(CASE WHEN region = 'merge' THEN premium END)", "the word MERGE"),
    ("SUM(CASE WHEN region = '<b>' THEN premium END)", "HTML tag"),
])
def test_a_text_superset_s_mcp_would_change_or_refuse_is_named(expression, said):
    """rc2's MCP saves a chart config's SQL metric as other text (an HTML entity unescaped) or refuses it (`;`, comment
    syntax, a DDL or DML word, a tag, even inside a quoted value): `sql_text_problem` says which, as
    `superset_text_problem` does for a label. The plan check asks it of a measure such a chart plots."""
    from mnemiq.superset.measures import sql_text_problem

    assert said in (sql_text_problem(expression) or ""), expression


def test_a_value_mnemiq_prints_as_a_template_marker_is_refused_naming_it(adapter):
    """An escape string printed as the deciders print it, decoded, can spell a marker the text as written does not:
    `E'\\x7b\\x7b 1 \\x7d\\x7d'` prints as `e'{{ 1 }}'`, which Superset renders as a template. Refused before it is
    decided, saying so, rather than refused by the proof for a reason it does not name."""
    escaped = "MAX(CASE WHEN region = E'\\x7b\\x7b 1 \\x7d\\x7d' THEN premium END)"
    refused = _check(adapter, _measure(expression=escaped))
    assert isinstance(refused, MeasureRefused) and refused.repairable, refused
    assert "template marker" in refused.reason and "{{" in refused.reason, refused.reason


def test_the_texts_superset_keeps_pass_its_check():
    from mnemiq.superset.measures import sql_text_problem

    for kept in ("SUM(premium)", "SUM(CASE WHEN a < b AND b <> c THEN 1 END)", "COUNT(created_at)", "SUM(x) / 2",
                 "MAX((SELECT MAX(claim.amount) FROM claim))", "SUM(CASE WHEN region = 'R&D' THEN 1 END)"):
        assert sql_text_problem(kept) is None, kept
    assert sql_text_problem("x" * 2001) is not None and sql_text_problem(" SUM(x)") is not None
    assert sql_text_problem("SUM(x)\u200b") is not None and sql_text_problem("SUM(xp_cmdshell)") is not None


ORACLE_SNAPSHOT = Snapshot(version="v1", source_id="only", created_at="t", columns=[
    Column(id=f"{table}.{name}", object_id=table, name=name, data_type=kind) for table, name, kind in [
        ("POLICY", "REGION", "VARCHAR2"), ("POLICY", "PREMIUM", "NUMBER"), ("POLICY", "ISSUED_ON", "DATE"),
        ("POLICY", "ISSUED", "TIMESTAMP"), ("CLAIM", "AMOUNT", "NUMBER")]])


@pytest.mark.parametrize("expression, decided", [
    ("MAX((SELECT MAX(AMOUNT) FROM CLAIM))", "MAX((SELECT MAX(CLAIM.AMOUNT) FROM CLAIM))"),
    ("SUM(PREMIUM) + MAX((SELECT MAX(REGION) FROM CLAIM))",
     'SUM(PREMIUM) + MAX((SELECT MAX("POLICY".REGION) FROM CLAIM))'),
    ("COUNT(CASE WHEN ISSUED < TIMESTAMP '2026-02-01 00:00:00' THEN 1 END)",
     "COUNT(CASE WHEN ISSUED < TO_TIMESTAMP('2026-02-01 00:00:00', 'YYYY-MM-DD HH24:MI:SS.FF6') THEN 1 END)"),
    ("COUNT(CASE WHEN ISSUED_ON = DATE '2026-01-05' THEN 1 END)",
     "COUNT(CASE WHEN (ISSUED_ON >= TO_DATE('2026-01-05', 'YYYY-MM-DD') AND ISSUED_ON < TO_DATE('2026-01-06', "
     "'YYYY-MM-DD')) THEN 1 END)"),
    ("COUNT(CASE WHEN ISSUED <= DATE '2026-01-31' THEN 1 END)",
     "COUNT(CASE WHEN ISSUED < TO_DATE('2026-02-01', 'YYYY-MM-DD') THEN 1 END)"),
])
def test_an_oracle_measure_is_sent_as_the_deciders_decided_it_for_oracle(superset_oracle, expression, decided):
    """On Oracle the expression sent is the statement the deciders approved as Oracle receives it: a subquery's names
    qualified, a typed literal as Oracle reads it. A DATE column holds a time of day on Oracle, so a bare date compared
    with one bounds the whole day, as on a timestamp."""
    from tests.superset_fake import RecordingClient, as_superset_runs

    adapter = SupersetSqlAdapter(RecordingClient(as_superset_runs(EMPTY)), database_id=7, schema="PUBLIC")
    checked = check_measure(_measure(expression=expression), source='"POLICY"', adapter=adapter,
                            snapshot=ORACLE_SNAPSHOT, grants=GrantSet(frozenset({"POLICY", "CLAIM"})),
                            guard_fanout=False)
    assert isinstance(checked, MeasureApproved), checked
    assert checked.measure.expression == decided
    assert checked.approved.target_sql.startswith(f'SELECT {decided} AS total_premium FROM "POLICY" ')


def test_measure_value_is_a_float_or_none():
    with FakeSuperset() as fake:
        rows = [{"total_premium": 12}]
        fake.reply("execute_sql", lambda request, authorization: EMPTY if request.get("force_refresh") or
                   _PROBE.search(request["sql"]) else {"success": True, "columns": [
                       {"name": "total_premium", "type": "int64"}], "rows": rows})
        adapter = SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken("tok")), database_id=7, schema="public")
        checked = _check(adapter, _measure())
        assert isinstance(checked, MeasureApproved)
        assert measure_value(checked.approved, adapter, 30.0) == 12.0
        rows.clear()
        assert measure_value(checked.approved, adapter, 30.0) is None


# The workflow that runs the Superset client on mcp 2.x. Read as text: no YAML parser is a dependency of the `dev` extra.
MCP_2X = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "mcp-2x.yml"


def test_the_mcp_2x_workflow_runs_this_module():
    """These tests drive the deciders through `SupersetMcp` over the wire to `FakeSuperset`, so they run where the
    client meets mcp 2.x too: the workflow's one pytest line names this module."""
    runs = [line for line in MCP_2X.read_text().splitlines() if re.search(r"\brun:.*\bpytest\b", line)]
    assert len(runs) == 1, f"expected one pytest line in {MCP_2X.name}, found {runs}"
    module = f"tests/{Path(__file__).name}"
    assert module in shlex.split(runs[0].split("run:", 1)[1]), f"{MCP_2X.name}'s pytest line does not run {module}"


_FAN_JOIN = "SELECT SUM(c.paid) AS paid FROM fact_claim c JOIN fact_premium p ON c.policy_id = p.policy_id"
_HISTORY_CASES = {
    "runs": (history_tests.TOP_REGION, history_tests.SNAPSHOT, history_tests.GRANTS, False, None),
    "table-not-granted": ("SELECT region, SUM(amount) AS total FROM claim GROUP BY region", history_tests.SNAPSHOT,
                          history_tests.GRANTS, False, "unauthorized_table"),
    "write": ("DELETE FROM policy", history_tests.SNAPSHOT, history_tests.GRANTS, False, None),
    "fan-out": (_FAN_JOIN, SNAPSHOT, GRANTS, True, "fan_out"),
}


@pytest.mark.parametrize("sql, snapshot, grants, guard, code", _HISTORY_CASES.values(), ids=_HISTORY_CASES.keys())
def test_run_decided_matches_history(sql, snapshot, grants, guard, code, caplog):
    """`run_decided` is the one decide-then-run path: on the history tests' own adapter, snapshot and grants it keeps
    exactly the rows `superset_history` keeps for a turn, and refuses exactly the statements history drops."""
    reply = history_tests._result(("east", 16667))
    with FakeSuperset() as fake:
        history_tests._serve(fake, reply)
        turn = history_tests._turn(sql, fingerprint=grants.fingerprint)
        with caplog.at_level("WARNING", logger="mnemiq.superset.history"):
            [kept] = superset_history([turn], grants=grants, snapshot=snapshot, adapter=history_tests._adapter(fake),
                                      timeout_s=30.0, values=None, guard_fanout=guard)
        decided = run_decided(sql, adapter=history_tests._adapter(fake), snapshot=snapshot, grants=grants,
                              timeout_s=30.0, guard_fanout=guard)
    if isinstance(decided, Refusal):
        assert kept.rows == [] and kept.columns == []
        if code is not None:
            assert decided.code.value == code and f"({code}," in caplog.text
    else:
        assert kept.columns == decided.table.column_names
        assert kept.rows == [list(row) for row in zip(*(c.to_pylist() for c in decided.table.columns))]
        assert kept.rows == [["east", 16667]]
    assert isinstance(decided, Refusal) is (sql != history_tests.TOP_REGION)

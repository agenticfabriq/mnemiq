"""`SupersetSqlAdapter`: mnemiq's statements run through Superset's `execute_sql` tool, and every answer read the way
the query runner and the proof seam need it.

Most tests drive the adapter over a recording client, which stands in for `SupersetMcp` without a wire, and the
query runner's `run` over the adapter, so each reading is checked where it lands: repaired, retried, or the end of the
turn. One test runs the adapter over the real client against the fake Superset, so the two are checked joined.
"""

from __future__ import annotations

import logging
import time

import pytest

from mnemiq.adapters.base import QueryCancelled, QueryTimedOut
from mnemiq.catalog import ColumnInfo, TableInfo
from mnemiq.enrichment.profiling import _UNAGGREGATABLE, UNSUPPORTED, profile_table
from mnemiq.execute.cut import sent_of
from mnemiq.execute.runner import ExecutionError, QueryCancelledError, SourceUnavailableError, run
from mnemiq.sql.guard import MAX_ROWS
from mnemiq.sql.prove import Proof, prove_outcome
from mnemiq.superset.adapter import JINJA_DELIMITERS, TRANSPORT_MARGIN_S, SupersetSqlAdapter, _outer_limit
from mnemiq.superset.extension import TOOL_PREFIX
from mnemiq.superset.client import (
    DelegatedToken,
    SupersetDenied,
    SupersetMcp,
    SupersetPermissionDenied,
    SupersetRefusedCaller,
    SupersetResponseTooLarge,
    SupersetToolError,
    SupersetUnavailable,
)
from mnemiq.superset.payload import ResultCut, SupersetAccessRefused, SupersetQueryFailed
from mnemiq.superset.settings import superset_dialect
from tests.superset_fake import FakeSuperset, RecordingClient, as_superset_runs

SQL = "SELECT region, count(*) AS policy_count FROM policies GROUP BY region"
REGION_COUNTS = {"success": True, "rows": [{"region": "west", "policy_count": 16666}],
                 "columns": [{"name": "region", "type": "object"}, {"name": "policy_count", "type": "int64"}],
                 "row_count": 1, "affected_rows": None, "execution_time": 0.012, "error": None, "error_type": None}
# What Superset answers a dry run: the statements it would run, and no rows or columns.
DRY_RUN = {"success": True, "rows": None, "columns": None, "row_count": None, "affected_rows": None,
           "error": None, "error_type": None,
           "statements": [{"original_sql": SQL, "executed_sql": SQL, "row_count": 0, "data": None}]}
# What Superset answers a statement that reads a table the person asking cannot see.
HIDDEN_TABLE_REFUSAL = {"success": False, "rows": None, "columns": None,
                        "error": "You need access to the following tables: `sales.secret_table`",
                        "error_type": "TABLE_SECURITY_ACCESS_ERROR"}


def _failed(error_type: str, error: str = "Superset's own words") -> dict:
    return {"success": False, "rows": None, "columns": None, "error": error, "error_type": error_type}


def _adapter(answer: dict | Exception | list = REGION_COUNTS, *, dry_runs: bool = False,
             **kwargs) -> SupersetSqlAdapter:
    """The adapter over a recording client answering `answer`, or each of a list of answers in turn, every statement it
    runs. The calls the adapter makes before each statement, on either dialect (`table_rules`, `tables_read`, the dry
    run), are answered as Superset answers them for a statement it runs as sent (`as_superset_runs`), and the answers
    are the statements' own; with `dry_runs`, `answer` answers each dry run too, for a test of the dry run itself."""
    if isinstance(answer, list):
        pending = list(answer)
        answer = lambda request: pending.pop(0)  # noqa: E731
    answer = as_superset_runs(answer, dry_runs=dry_runs)
    return SupersetSqlAdapter(RecordingClient(answer), database_id=7, schema="sales", **kwargs)


def _runs(adapter: SupersetSqlAdapter) -> list:
    """The `execute_sql` calls that ran a statement: not a dry run, nor any other tool's call."""
    return [call for call in adapter.client.calls if call.tool == "execute_sql" and not call.request.get("dry_run")]


def _sent(adapter: SupersetSqlAdapter) -> list:
    """The `execute_sql` calls, dry runs among them: every call but the extension's `table_rules` and `tables_read`,
    which the adapter asks before each statement (`as_superset_runs` answers them)."""
    return [call for call in adapter.client.calls if call.tool == "execute_sql"]


def test_request_names_database_schema_and_timeout():
    adapter = _adapter()
    table = adapter.execute_arrow(SQL)
    # `table_rules` for the tables it reads, `tables_read` and the dry run it is checked by, then the statement.
    assert [call.tool for call in adapter.client.calls] == [TOOL_PREFIX + "table_rules", TOOL_PREFIX + "tables_read",
                                                            "execute_sql", "execute_sql"]
    # No `limit`, which would replace the statement's own LIMIT, and no `template_params`.
    dry, real = (call.request for call in _sent(adapter))
    assert real == {"database_id": 7, "sql": SQL, "schema": "sales", "timeout": 30}
    assert dry == {**real, "dry_run": True}
    assert table.to_pylist() == [{"region": "west", "policy_count": 16666}]
    assert adapter.dialect == superset_dialect() == "postgres"


def test_data_statements_never_force_refresh():
    """Only the catalogue asks Superset to skip its result cache. A data statement may be answered from it: Superset
    keys a cached result on the statement after its row rules are applied, and checks access before it looks. Asked on
    an adapter that has already read its catalogue, so a catalogue read cannot change what a data statement sends."""

    def answer(request: dict) -> dict:
        if "pg_catalog" in request["sql"]:
            return {"success": True, "rows": [], "columns": [{"name": "function_name", "type": "object"}]}
        return DRY_RUN if request.get("dry_run") else REGION_COUNTS

    adapter = _adapter(answer)
    adapter.user_functions()
    assert _sent(adapter)[0].request["force_refresh"] is True
    adapter.execute_arrow(SQL)
    adapter.execute(SQL)
    adapter.validate(SQL)
    adapter.dry_run(SQL)
    data = [call.request for call in _sent(adapter)[1:]]
    assert len(data) == 7  # each statement's dry run, and the statement; `dry_run`'s own alone
    for request in data:
        assert "force_refresh" not in request
        assert set(request) - {"dry_run"} == {"database_id", "sql", "schema", "timeout"}


def test_execute_returns_rows_as_tuples_in_column_order():
    assert _adapter().execute(SQL) == [("west", 16666)]


@pytest.mark.parametrize(("asked", "sent"), [(0.2, 1), (29.5, 30), (900, 300), (None, 30), (60, 60)])
def test_timeout_is_clamped_to_superset_range(asked, sent):
    """Superset takes whole seconds from 1 to 300 (`ExecuteSqlRequest.timeout`); a part second rounds up, so a query
    is never given less time than it asked for."""
    adapter = _adapter()
    adapter.execute_arrow(SQL, timeout_s=asked)
    timeout = _sent(adapter)[0].request["timeout"]
    assert timeout == sent
    assert type(timeout) is int


def test_the_adapter_default_timeout_is_its_own():
    adapter = _adapter(timeout_s=120.0)
    adapter.execute_arrow(SQL)
    assert _sent(adapter)[0].request["timeout"] == 120


@pytest.mark.parametrize("method", ["execute_arrow", "validate", "dry_run"])
@pytest.mark.parametrize("asked", [0.2, 29.5, 900, None])
def test_the_transport_waits_out_supersets_own_timeout(method, asked):
    """Superset's own `timed_out` answer has to arrive before the transport gives up, or a slow query reads as an
    outage instead of a timeout."""
    adapter = _adapter(DRY_RUN if method == "dry_run" else REGION_COUNTS)
    if method == "execute_arrow":
        adapter.execute_arrow(SQL, timeout_s=asked)
    else:
        getattr(adapter, method)(SQL)
    call = _sent(adapter)[0]
    assert TRANSPORT_MARGIN_S == 15.0
    assert call.timeout_s == call.request["timeout"] + TRANSPORT_MARGIN_S


@pytest.mark.parametrize("delimiter", JINJA_DELIMITERS)
def test_jinja_delimiters_are_never_sent(delimiter):
    """Superset renders a statement as a Jinja template before it runs it, so a statement holding a template marker
    could run as something other than what was proved."""
    assert JINJA_DELIMITERS == ("{{", "{%", "{#")
    sql = f"SELECT '{delimiter} x' AS label FROM policies"
    for method in ("execute_arrow", "execute", "validate", "dry_run"):
        adapter = _adapter()
        with pytest.raises(SupersetQueryFailed) as caught:
            getattr(adapter, method)(sql)
        assert adapter.client.calls == [], method
        assert delimiter in str(caught.value)


def test_validate_runs_the_statement_as_an_empty_subquery():
    adapter = _adapter(_answer_with_no_rows())
    assert adapter.validate(SQL) is None
    assert _runs(adapter)[0].request == {
        "database_id": 7, "sql": f"SELECT * FROM ({SQL}) AS mnemiq_probe WHERE 1 = 0", "schema": "sales",
        "timeout": 30}


def test_validate_drops_a_trailing_semicolon():
    adapter = _adapter(_answer_with_no_rows())
    adapter.validate(f"{SQL};\n")
    assert _sent(adapter)[0].request["sql"] == f"SELECT * FROM ({SQL}) AS mnemiq_probe WHERE 1 = 0"


@pytest.fixture(params=["postgres", "oracle"])
def dialect(request):
    """Superset mode's dialect for one test: PostgreSQL's, the default, or Oracle's (`superset_oracle`)."""
    if request.param == "oracle":
        request.getfixturevalue("superset_oracle")
    assert superset_dialect() == request.param
    return request.param


# The probe each dialect is sent: Oracle refuses `AS` before a table alias; PostgreSQL's stays as it was.
PROBES = {"postgres": f"SELECT * FROM ({SQL}) AS mnemiq_probe WHERE 1 = 0",
          "oracle": f"SELECT * FROM ({SQL}) mnemiq_probe WHERE 1 = 0"}
# Oracle's probe again, selecting a constant: sent only where Oracle refused the first for a result holding two columns
# of one name (ORA-00918), which `SELECT *` over the subquery cannot read and a statement Oracle runs may hold.
CONSTANT_PROBE = f"SELECT 1 FROM ({SQL}) mnemiq_probe WHERE 1 = 0"
# Oracle's words for two columns of one name, as Superset sends them (measured live).
TWO_NAMED_ID = "oracle error: ORA-00918: ID: column ambiguously specified - appears in  and"


def test_validate_probe_has_no_as_before_its_alias(dialect):
    """Under Superset mode's Oracle dialect the probe is sent as every statement is, its table aliased by its own name
    (`names.for_superset`)."""
    adapter = _adapter(_answer_with_no_rows())
    assert adapter.dialect == dialect
    adapter.validate(f"{SQL};\n")
    sent = PROBES["postgres"] if dialect == "postgres" else \
        PROBES["oracle"].replace("FROM policies", 'FROM policies "POLICIES"')
    assert [call.request["sql"] for call in _runs(adapter)] == [sent]


def test_the_probe_follows_the_adapters_own_dialect():
    """An adapter built for a dialect it names writes that dialect's probe, whatever Superset mode's is."""
    adapter = _adapter(_answer_with_no_rows(), dialect="oracle")
    adapter.validate(SQL)
    assert [call.request["sql"] for call in _runs(adapter)] == [PROBES["oracle"]]


def _on_oracle(sql: str) -> str:
    """`sql` as an Oracle adapter sends it: the table aliased by its stored name (`names.for_superset`)."""
    return sql.replace("FROM policies", 'FROM policies "POLICIES"')


def test_an_oracle_probe_refused_for_two_columns_of_one_name_is_sent_again_selecting_a_constant(superset_oracle):
    """Oracle refuses `SELECT *` over a subquery whose result holds two columns of one name (ORA-00918), though it runs
    the statement: the probe is sent again selecting a constant, and the statement is proven by that answer."""
    adapter = _adapter([_failed("failed", TWO_NAMED_ID), _answer_with_no_rows()])
    assert adapter.validate(SQL) is None
    assert [call.request["sql"] for call in _runs(adapter)] == [_on_oracle(PROBES["oracle"]),
                                                               _on_oracle(CONSTANT_PROBE)]


def test_an_oracle_statement_whose_own_name_is_ambiguous_is_refused_by_the_second_probe_too(superset_oracle):
    """A name the statement itself leaves ambiguous is ORA-00918 for the constant probe too: refused, with Oracle's
    words, after the two probes."""
    adapter = _adapter([_failed("failed", TWO_NAMED_ID), _failed("failed", TWO_NAMED_ID)])
    with pytest.raises(SupersetQueryFailed) as caught:
        adapter.validate(SQL)
    assert str(caught.value) == TWO_NAMED_ID
    assert len(_runs(adapter)) == 2


@pytest.mark.parametrize("error", ["oracle error: ORA-00932: expression ('n/a') is of data type CHAR, which is "
                                   "incompatible with expected data type NUMBER",
                                   'oracle error: ORA-00904: "REGOIN": invalid identifier'])
def test_an_oracle_probe_refused_for_anything_else_is_not_sent_again(superset_oracle, error):
    """Any other refusal of the probe, a type error in any column included, is the statement's: raised, with no
    second probe."""
    adapter = _adapter([_failed("failed", error)])
    with pytest.raises(SupersetQueryFailed) as caught:
        adapter.validate(SQL)
    assert str(caught.value) == error
    assert [call.request["sql"] for call in _runs(adapter)] == [_on_oracle(PROBES["oracle"])]


def test_an_oracle_refusal_that_only_quotes_ora_00918_is_not_sent_again(superset_oracle):
    """Only Oracle's own code for the refusal sends the probe again: a type error whose text quotes `ORA-00918` in a
    literal of the statement is the statement's, raised with no second probe."""
    error = "oracle error: ORA-00932: expression ('ORA-00918:') is of data type CHAR, which is incompatible"
    adapter = _adapter([_failed("failed", error)])
    with pytest.raises(SupersetQueryFailed) as caught:
        adapter.validate(SQL)
    assert str(caught.value) == error
    assert [call.request["sql"] for call in _runs(adapter)] == [_on_oracle(PROBES["oracle"])]


def test_a_postgres_probe_is_sent_once_whatever_the_refusal():
    adapter = _adapter([_failed("failed", TWO_NAMED_ID)])
    with pytest.raises(SupersetQueryFailed):
        adapter.validate(SQL)
    assert [call.request["sql"] for call in _runs(adapter)] == [PROBES["postgres"]]


def test_validate_raises_what_superset_refuses():
    with pytest.raises(SupersetQueryFailed) as caught:
        _adapter(_failed("failed", 'column "regoin" does not exist')).validate(SQL)
    assert str(caught.value) == 'column "regoin" does not exist'


def test_dry_run_sends_dry_run():
    adapter = _adapter(DRY_RUN)
    assert adapter.dry_run(SQL) is None
    assert _sent(adapter)[0].request == {"database_id": 7, "sql": SQL, "schema": "sales", "timeout": 30,
                                               "dry_run": True}


def test_dry_run_reads_a_failure_as_a_run_does():
    """A dry run that Superset refuses raises what the same refusal raises from a run; whatever a successful dry run
    carries, it returns nothing."""
    with pytest.raises(SupersetAccessRefused):
        _adapter(HIDDEN_TABLE_REFUSAL, dry_runs=True).dry_run(SQL)
    with pytest.raises(QueryTimedOut):
        _adapter(_failed("timed_out"), dry_runs=True).dry_run(SQL)
    doubled = {**REGION_COUNTS, "columns": [{"name": "id", "type": "int64"}] * 2, "_response_truncated": True}
    assert _adapter(doubled).dry_run(SQL) is None


def test_source_unavailable_is_true_for_an_outage_and_every_refusal_of_the_caller():
    adapter = _adapter()
    for unanswered in (SupersetUnavailable("down"), SupersetRefusedCaller("401"), SupersetPermissionDenied("role"),
                       SupersetDenied("no"), QueryTimedOut("slow"), QueryCancelled("stopped")):
        assert adapter.source_unavailable(unanswered) is True, unanswered
    for answered in (SupersetToolError("tool"), SupersetQueryFailed("bad column"), SupersetAccessRefused("refused"),
                     ResultCut("cut"), RuntimeError("other")):
        assert adapter.source_unavailable(answered) is False, answered


def test_the_proof_reads_an_unanswered_probe_as_unavailable():
    assert prove_outcome(_adapter(SupersetRefusedCaller("401")), SQL).proof is Proof.UNAVAILABLE
    assert prove_outcome(_adapter(_failed("timed_out")), SQL).proof is Proof.UNAVAILABLE
    assert prove_outcome(_adapter(_failed("failed", "syntax error")), SQL).proof is Proof.REJECTED
    assert prove_outcome(_adapter(_answer_with_no_rows()), SQL).proof is Proof.ACCEPTED


def test_cut_result_is_repaired_not_an_outage():
    cut = {**REGION_COUNTS, "_response_truncated": True, "_truncation_notes": ["Result truncated: 1 of 90000 rows"]}
    with pytest.raises(ExecutionError) as caught:
        run(_adapter(cut), SQL)
    assert type(caught.value) is ExecutionError
    assert "aggregate, or select fewer rows or columns" in caught.value.repair_text


TOO_LARGE = SupersetResponseTooLarge("Superset's answer to execute_sql was larger than its MCP service will send; ask "
                                     "for less", detail="Error: Response too large: 61,234 bytes (limit: 50,000)")


@pytest.mark.parametrize("method", ["execute_arrow", "execute"])
def test_a_result_too_large_to_send_reads_as_cut(method):
    """Superset's MCP service refuses a result too large to send when dropping rows does not bring it under its size.
    That reads as a cut result does: one exception for a result too large, the statement's to make smaller."""
    with pytest.raises(ResultCut) as caught:
        getattr(_adapter(TOO_LARGE), method)(SQL)
    assert caught.value.__cause__ is TOO_LARGE
    assert "aggregate, or select fewer rows or columns" in str(caught.value)
    assert "61,234" not in str(caught.value)


def test_a_result_too_large_to_send_is_repaired_not_an_outage():
    with pytest.raises(ExecutionError) as caught:
        run(_adapter(TOO_LARGE), SQL)
    assert type(caught.value) is ExecutionError
    assert "aggregate, or select fewer rows or columns" in caught.value.repair_text


def test_a_dry_run_too_large_to_send_raises_as_itself():
    """A dry run returns no rows to make fewer of, and grants read its failures as Superset's tool errors, so it
    raises as itself."""
    with pytest.raises(SupersetResponseTooLarge):
        _adapter(TOO_LARGE, dry_runs=True).dry_run(SQL)


def test_timeout_reads_as_timeout():
    with pytest.raises(ExecutionError) as caught:
        run(_adapter(_failed("timed_out", "Query exceeded the timeout limit")), SQL, timeout_s=30)
    assert type(caught.value) is ExecutionError
    assert caught.value.message.startswith("The query timed out after 30")


def test_a_statement_still_running_at_the_transport_deadline_reads_as_timed_out(monkeypatch):
    """Superset's own time limit ends no statement: it fires once the database call returns (measured on 7.0.0rc2), so
    a statement running past its limit and the transport's margin is still running when the transport gives up. Over
    the real client that reads as the statement's time limit (`QueryTimedOut`), which the runner gives the model to
    make cheaper, never as Superset being unavailable, which would tell the person to try again."""
    import mnemiq.superset.adapter as adapter_module

    monkeypatch.setattr(adapter_module, "TRANSPORT_MARGIN_S", 0.5)

    def slow(request, authorization):
        time.sleep(3)
        return REGION_COUNTS

    with FakeSuperset() as fake:
        fake.reply("execute_sql", slow)
        adapter = SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken("tok")), database_id=7, schema="sales")
        with pytest.raises(QueryTimedOut):
            adapter.execute_arrow(SQL, timeout_s=1)
        with pytest.raises(ExecutionError) as caught:
            run(adapter, SQL, timeout_s=1)
    assert type(caught.value) is ExecutionError
    assert caught.value.message.startswith("The query timed out after 1")
    assert adapter.terminal_refusal is None


@pytest.mark.parametrize("cut", [False, True], ids=["stream ended", "connection cut"])
def test_a_response_that_ends_before_its_result_reads_as_an_outage(monkeypatch, cut):
    """Superset's response to the statement ends without its result (a worker restarted, a proxy cut the connection):
    that is Superset not answering, which the runner reads as the source unavailable, never as the statement's time
    limit. mcp 2.x reports the closed response at once; 1.x waits out the transport's deadline, and that deadline must
    not read as a statement still running, which would have the model make a statement cheaper that never ran long."""
    import mnemiq.superset.adapter as adapter_module

    monkeypatch.setattr(adapter_module, "TRANSPORT_MARGIN_S", 0.5)
    with FakeSuperset() as fake:
        fake.reply("execute_sql", lambda request, authorization: REGION_COUNTS)
        fake.close_stream_before_result(cut=cut, tool="execute_sql")
        adapter = SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken("tok")), database_id=7, schema="sales")
        with pytest.raises(SupersetUnavailable):
            adapter.execute_arrow(SQL, timeout_s=1)
        with pytest.raises(SourceUnavailableError):
            run(adapter, SQL, timeout_s=1)
    assert adapter.terminal_refusal is None


def test_stopped_reads_as_cancelled():
    with pytest.raises(QueryCancelledError):
        run(_adapter(_failed("stopped")), SQL)


@pytest.mark.parametrize("answer", [
    SupersetUnavailable("Superset's MCP service could not be reached", detail="ConnectError: refused"),
    _failed("OAUTH2_REDIRECT", "You don't have permission to access the data. Please authenticate."),
])
def test_unavailable_reads_as_outage(answer):
    with pytest.raises(SourceUnavailableError):
        run(_adapter(answer), SQL)


@pytest.mark.parametrize("refusal", [
    SupersetRefusedCaller("Superset did not accept the credential this request carries (HTTP 401)"),
    SupersetPermissionDenied("Superset's roles for this user do not permit execute_sql"),
    SupersetDenied("Superset refused execute_sql and did not say why"),
])
def test_refused_caller_ends_the_turn(refusal):
    """A token Superset stops accepting mid-ask is the end of the turn, never a statement for the model to repair:
    every repair would carry the same token and be refused again."""
    with pytest.raises(SourceUnavailableError) as caught:
        run(_adapter(refusal), SQL)
    assert caught.value.source_detail == str(refusal)


def test_access_refusal_text_never_leaves_the_log(caplog):
    """Superset's text can name a table the person asking cannot see; it goes to the log and nowhere else."""
    with caplog.at_level(logging.WARNING, logger="mnemiq.superset"), pytest.raises(ExecutionError) as caught:
        run(_adapter(HIDDEN_TABLE_REFUSAL), SQL)
    assert "secret_table" in caplog.text
    exc = caught.value
    assert not isinstance(exc, SourceUnavailableError)
    assert exc.source_detail == "Superset refused access to something this query reads."
    for shown in (exc.message, exc.source_detail, exc.repair_text, str(exc)):
        assert "secret_table" not in shown


def test_runs_through_the_real_client():
    """The adapter over `SupersetMcp`, against the fake Superset: the request reaches Superset as the adapter built it,
    carrying the caller's bearer, and its payload reads as the table."""
    with FakeSuperset() as fake:
        fake.reply("execute_sql", lambda request, authorization: REGION_COUNTS)
        adapter = SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken("tok")), database_id=7, schema="sales")
        assert adapter.execute(SQL) == [("west", 16666)]
    dry, real = [call for call in fake.calls if call.tool == "execute_sql"]
    assert real.request == {"database_id": 7, "sql": SQL, "schema": "sales", "timeout": 30}
    assert dry.request == {**real.request, "dry_run": True}
    assert real.authorization == dry.authorization == "Bearer tok"


@pytest.mark.parametrize("text", [
    "Permission denied: can_execute_sql_query on SQLLab for user west (tool: execute_sql)",
    "Permission denied for execute_sql: You don't have access to this resource.",
], ids=["role denial", "generic denial"])
def test_a_refusal_from_the_wire_ends_the_turn(text):
    """A refusal as Superset sends it, after the `Error: ` it puts before every error, reaches the runner over the real
    client as the end of the turn, never as a statement for the model to repair."""
    with FakeSuperset() as fake:
        fake.reply("execute_sql", lambda request, authorization: PermissionError(text))
        adapter = SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken("tok")), database_id=7, schema="sales")
        with pytest.raises(SourceUnavailableError):
            run(adapter, SQL)


def _answer_with_no_rows() -> dict:
    return {**REGION_COUNTS, "rows": [], "row_count": 0}


TERMINAL = {
    "refused-caller": lambda: SupersetRefusedCaller("Superset did not accept the credential this request carries "
                                                    "(HTTP 401)"),
    "permission-denied": lambda: SupersetPermissionDenied("Superset's roles for this user do not permit execute_sql"),
    "denied": lambda: SupersetDenied("Superset refused execute_sql and did not say why"),
}


@pytest.mark.parametrize("make", TERMINAL.values(), ids=TERMINAL.keys())
def test_the_adapter_remembers_the_first_terminal_refusal(make):
    """The runner reads a refusal of the caller, or of the caller's roles, or one Superset does not explain, as a
    source that did not answer, and the function inventory as one it could not ask; the refusal's kind survives on
    the adapter, so the request can end as that refusal. Every call is watched, a dry run, a run and the catalogue
    included, and the first refusal is the one kept."""
    first = make()
    adapter = _adapter(first, dry_runs=True)
    assert adapter.terminal_refusal is None
    with pytest.raises(type(first)):
        adapter.dry_run(SQL)
    adapter.client.answer = make()
    with pytest.raises(SourceUnavailableError):
        run(adapter, SQL)
    with pytest.raises(type(first)):
        adapter.user_functions()
    assert adapter.terminal_refusal is first


@pytest.mark.parametrize("before", ["permission-denied", "denied"])
def test_a_refused_caller_outranks_an_earlier_terminal_refusal(before):
    """Signing in again is the one thing the person can do that might help, so a refusal of the caller met at any
    point is the one kept, over another terminal refusal met before it; nothing met after it replaces it."""
    adapter = _adapter(TERMINAL[before](), dry_runs=True)
    with pytest.raises(Exception):
        adapter.execute(SQL)
    caller = TERMINAL["refused-caller"]()
    adapter.client.answer = caller
    with pytest.raises(SupersetRefusedCaller):
        adapter.dry_run(SQL)
    adapter.client.answer = TERMINAL[before]()
    with pytest.raises(Exception):
        adapter.validate(SQL)
    assert adapter.terminal_refusal is caller


@pytest.mark.parametrize("answer", [
    SupersetUnavailable("Superset's MCP service could not be reached"),
    SupersetToolError("Superset's execute_sql tool failed"),
    SupersetResponseTooLarge("Superset's answer to execute_sql was larger than its MCP service will send"),
    HIDDEN_TABLE_REFUSAL,
    _failed("timed_out"),
    _failed("stopped"),
    _failed("GENERIC_DB_ENGINE_ERROR"),
], ids=["unavailable", "tool-error", "too-large", "access-refused", "timed-out", "stopped", "statement-failed"])
def test_no_other_failure_is_remembered(answer):
    """A table Superset refuses stays the model's to repair, and an outage, a tool error, a cut result, a time limit
    and a cancel keep the readings they have: none of them is a refusal of the caller."""
    adapter = _adapter(answer, dry_runs=True)
    for call in (adapter.execute, adapter.dry_run, adapter.validate):
        with pytest.raises(Exception):
            call(SQL)
    with pytest.raises(Exception):
        adapter.user_functions()
    assert adapter.terminal_refusal is None


# ---------------------------------------------------------------- an answer larger than one response


def _rows(n: int) -> dict:
    return {**REGION_COUNTS, "rows": [{"region": f"r{i}", "policy_count": i} for i in range(n)], "row_count": n}


# rc2 cut the answer to fit: the top-level rows it kept are the answer's first rows.
CUT = {**_rows(2), "_response_truncated": True, "_truncation_notes": ["Result truncated: 2 of 250 rows returned"]}


def test_a_cut_answer_is_its_prefix_marked():
    adapter = _adapter(CUT)
    table = adapter.execute_answer(SQL)
    assert table.num_rows == 2 and sent_of(table) == 2
    assert len(_runs(adapter)) == 1


def test_a_refused_answer_is_asked_again_with_a_limit_sized_from_the_refusal():
    """61,234 bytes against a 50,000 limit, for at most the deciders' 1,000 rows: asked again for 653 rows."""
    adapter = _adapter([TOO_LARGE, REGION_COUNTS])
    table = adapter.execute_answer(SQL)
    first, second = _runs(adapter)
    assert "limit" not in first.request and second.request["limit"] == 653
    assert table.num_rows == 1 and sent_of(table) is None  # fewer rows than asked for: the whole answer
    assert sent_of(_adapter([TOO_LARGE, _rows(653)]).execute_answer(SQL)) == 653


def test_a_re_asked_answer_that_comes_back_cut_is_its_prefix():
    assert sent_of(_adapter([TOO_LARGE, CUT]).execute_answer(SQL)) == 2


def test_refused_at_every_size_down_to_one_row_is_a_cut_result():
    """The same refusal after a re-ask says the limit did not bind, so one row is asked for; one row refused is a row too
    large to send, and ends it, as a result too large always did."""
    adapter = _adapter([TOO_LARGE] * 4)
    with pytest.raises(ResultCut):
        adapter.execute_answer(SQL)
    assert [call.request.get("limit") for call in _runs(adapter)] == [None, 653, 1]


def test_a_refusal_without_its_sizes_is_a_cut_result():
    bare = SupersetResponseTooLarge("Superset's answer to execute_sql was larger than its MCP service will send; ask "
                                    "for less", detail="Error: the answer was too large")
    adapter = _adapter([bare])
    with pytest.raises(ResultCut):
        adapter.execute_answer(SQL)
    assert len(_runs(adapter)) == 1


def test_an_answer_cut_to_no_rows_is_a_cut_result():
    with pytest.raises(ResultCut):
        _adapter({**_rows(0), "_response_truncated": True}).execute_answer(SQL)


def test_an_answer_run_reads_through_execute_answer_and_other_runs_still_refuse_a_cut():
    """The runner's `answer=True` is the answer's read; every other run of the same cut payload is repaired as before."""
    assert sent_of(run(_adapter(CUT), SQL, answer=True).table) == 2
    with pytest.raises(ExecutionError):
        run(_adapter(CUT), SQL)


def test_a_re_ask_never_asks_for_more_rows_than_the_statement_limits():
    """`execute_sql`'s limit replaces the statement's own, so a re-ask of `LIMIT 10` asks for fewer than 10, never more."""
    adapter = _adapter([TOO_LARGE, REGION_COUNTS])
    adapter.execute_answer("SELECT region FROM policies LIMIT 10")
    assert _runs(adapter)[1].request["limit"] == 6  # floor(10 * 50,000 / 61,234 * 0.8)


@pytest.mark.parametrize(("sql", "bound"), [
    ("SELECT region FROM policies FETCH FIRST 20 ROWS ONLY", 20),
    ("SELECT region FROM policies OFFSET 5 ROWS FETCH FIRST 20 ROWS ONLY", 20),
    ("SELECT region FROM policies OFFSET 5 ROWS FETCH NEXT 20 ROWS ONLY", 20),
    ("SELECT region FROM policies FETCH NEXT 1 ROW ONLY", 1),
    ("SELECT region FROM a UNION ALL SELECT region FROM b FETCH FIRST 20 ROWS ONLY", 20),
    ("WITH r AS (SELECT region FROM policies) SELECT region FROM r FETCH FIRST 20 ROWS ONLY", 20),
    # The cap the deciders write on Oracle, and a count past it, which is read as the cap.
    ("SELECT region FROM policies FETCH FIRST 1000 ROWS ONLY", MAX_ROWS),
    ("SELECT region FROM policies FETCH FIRST 5000 ROWS ONLY", MAX_ROWS),
    ("SELECT region FROM policies OFFSET 5 ROWS", MAX_ROWS),
    ("SELECT region FROM policies", MAX_ROWS),
    # A share of the rows, and a count that keeps its ties, are no number of rows: Superset's `limit` takes their
    # place, so 15 rows asked again of a 20 PERCENT that is 10 rows would answer more than the statement asks.
    ("SELECT region FROM policies FETCH FIRST 20 PERCENT ROWS ONLY", None),
    ("SELECT region FROM policies ORDER BY region FETCH FIRST 20 ROWS WITH TIES", None),
    ("SELECT region FROM policies FETCH FIRST ROW ONLY", None),
    ("SELECT region FROM policies FETCH FIRST :n ROWS ONLY", None),
    ("SELECT region FROM policies FETCH FIRST 2.5 ROWS ONLY", None),
])
def test_outer_limit_reads_fetch_first_and_offset(sql, bound):
    assert _outer_limit(sql, "oracle") == bound


@pytest.mark.parametrize(("sql", "bound"), [
    ("SELECT region FROM policies LIMIT 20", 20),
    ("SELECT region FROM policies LIMIT 20 OFFSET 5", 20),
    ("SELECT region FROM policies LIMIT 5000", MAX_ROWS),
    ("SELECT region FROM policies", MAX_ROWS),
    ("SELECT region FROM policies FETCH FIRST 20 ROWS ONLY", None),
])
def test_outer_limit_on_postgres_reads_its_limit_as_it_did(sql, bound):
    assert _outer_limit(sql, "postgres") == bound


@pytest.mark.parametrize(("sql", "asked"), [
    ("SELECT region FROM policies FETCH FIRST 1000 ROWS ONLY", 653),
    ("SELECT region FROM policies OFFSET 5 ROWS FETCH NEXT 10 ROWS ONLY", 6),  # floor(10 * 50,000 / 61,234 * 0.8)
])
def test_an_oracle_answer_too_large_is_asked_again_below_its_fetch_first(superset_oracle, sql, asked):
    """On Oracle the deciders bound every statement with FETCH FIRST, so an answer refused as too large is asked again
    below it, as a LIMIT is on PostgreSQL."""
    adapter = _adapter([TOO_LARGE, _rows(asked)])
    table = adapter.execute_answer(sql)
    first, second = _runs(adapter)
    assert "limit" not in first.request and second.request["limit"] == asked
    assert sent_of(table) == asked


def test_an_answer_reads_its_row_limit_in_the_adapters_own_dialect():
    """An adapter built for Oracle reads FETCH FIRST whatever Superset mode's dialect is, as it writes its probe."""
    assert superset_dialect() != "oracle"
    adapter = _adapter([TOO_LARGE, _rows(6)], dialect="oracle")
    adapter.execute_answer("SELECT region FROM policies FETCH FIRST 10 ROWS ONLY")
    assert _runs(adapter)[1].request["limit"] == 6


def test_a_statement_whose_limit_cannot_be_read_is_not_asked_again():
    adapter = _adapter([TOO_LARGE])
    with pytest.raises(ResultCut):
        adapter.execute_answer("SELECT region FROM policies LIMIT 2 + 3")
    assert len(_runs(adapter)) == 1


def test_a_statement_mnemiq_cannot_read_is_not_sent():
    """Which tables a statement reads decides which are read through a derived table, so a text mnemiq cannot read as
    one query is not sent, on PostgreSQL as on Oracle."""
    adapter = _adapter()
    with pytest.raises(SupersetQueryFailed, match="not sent"):
        adapter.execute_answer("SELEC this is not a statement")
    assert _sent(adapter) == []


def _sized(rows: int, width: int, allowed: int = 50_000, first: int | None = None):
    """A source holding `rows` rows of `width` characters that answers as rc2 does: each row twice (`rows` and the
    statement's own data), refused, with its size, when the answer passes `allowed` bytes."""
    import json

    def answer(request):
        n = min(rows, request.get("limit") or rows)
        data = [{"region": f"r{i:04}", "wide": "x" * (first if i == 0 and first is not None else width)}
                for i in range(n)]
        payload = {**REGION_COUNTS, "columns": [{"name": "region", "type": "object"}, {"name": "wide", "type": "object"}],
                   "rows": data, "row_count": n, "statements": [{"data": {"rows": data}}]}
        size = len(json.dumps(payload))
        if size > allowed:
            return SupersetResponseTooLarge("too large", detail=f"Error: Response too large: {size:,} bytes "
                                                                f"(limit: {allowed:,})")
        return payload
    return answer


def test_a_wide_result_of_few_rows_is_answered_with_the_rows_that_fit():
    """30 rows of 2,000 characters: a re-ask sized from the deciders' cap does not bind, so one row is measured, and the
    next ask is sized from it."""
    adapter = _adapter(_sized(30, 2000))
    table = adapter.execute_answer(SQL)
    limits = [call.request.get("limit") for call in _runs(adapter)]
    assert 1 in limits and len(limits) <= 4, limits
    assert sent_of(table) == table.num_rows and 5 <= table.num_rows < 30, (table.num_rows, limits)


def test_a_short_first_row_before_wide_ones_keeps_the_row_it_measured():
    """The one row measured is narrower than the rest, so the ask sized from it is refused again: the measured row is
    still the answer's first, and it is the answer, said so, rather than none."""
    adapter = _adapter(_sized(30, 2000, first=10))
    table = adapter.execute_answer(SQL)
    limits = [call.request.get("limit") for call in _runs(adapter)]
    assert sent_of(table) == table.num_rows >= 1 and table.column("region")[0].as_py() == "r0000", limits
    assert limits[-1] is not None and limits[-1] < limits[1], limits  # the ask after the measure stays below the refused one


def test_the_ask_after_the_measure_stays_below_the_last_refused_one():
    """Five rows of 20,000 characters under `LIMIT 50`: the one-row measure would size the next ask past the 10 rows
    just refused; it stays below them."""
    adapter = _adapter(_sized(5, 20000, first=10))
    adapter.execute_answer("SELECT region, wide FROM policies LIMIT 50")
    limits = [call.request.get("limit") for call in _runs(adapter)]
    assert limits[2] == 1 and limits[-1] < limits[1], limits


# The column types no aggregate may read, by dialect, as the dialect's catalogue names them, upper-cased: Oracle's are
# profiling's own, its large objects, LONGs, VECTOR, XMLTYPE and the row ids.
UNAGGREGATABLE = {"postgres": {"JSON", "XML", "POINT", "LINE", "LSEG", "BOX", "PATH", "POLYGON", "CIRCLE"},
                  "oracle": {"CLOB", "NCLOB", "BLOB", "LONG", "LONG RAW", "BFILE", "VECTOR", "XMLTYPE", "ROWID",
                             "UROWID"}}


def test_unaggregatable_types_follow_the_dialect(dialect):
    """On Oracle the adapter's types are profiling's own for Oracle, one list for every Oracle source, whichever
    adapter reads it; PostgreSQL's are the adapter's."""
    assert _adapter().unaggregatable_types == UNAGGREGATABLE[dialect]
    assert _adapter(dialect="oracle").unaggregatable_types == UNAGGREGATABLE["oracle"] == _UNAGGREGATABLE["oracle"]


def _counts(request: dict) -> dict:
    """One row of counts, a column for each `count(` the statement holds."""
    n = request["sql"].count("count(")
    names = ("count", *(f"count__{i}" for i in range(1, n)))
    return {**REGION_COUNTS, "rows": [dict.fromkeys(names, 7)],
            "columns": [{"name": name, "type": "int64"} for name in names], "row_count": 1}


def test_profiling_through_an_oracle_adapter_leaves_its_large_objects_out_of_counts(superset_oracle):
    """Profiling reads the adapter's types in place of its own: a CLOB is never counted, a VARCHAR2 is. The table is
    sent as Superset names it (`names.for_superset`)."""
    adapter = _adapter(_counts)
    stats = profile_table(adapter, TableInfo("DOCS", [ColumnInfo("ID", "NUMBER"), ColumnInfo("BODY", "CLOB"),
                                                      ColumnInfo("TITLE", "VARCHAR2(200)")]))
    sent = [call.request["sql"] for call in _runs(adapter)]
    assert sent == ['SELECT count(*), count(DISTINCT "ID"), count("ID"), count(DISTINCT "TITLE"), count("TITLE") '
                    'FROM docs "DOCS"']
    assert {s.column: s.measurement for s in stats}["BODY"] == UNSUPPORTED

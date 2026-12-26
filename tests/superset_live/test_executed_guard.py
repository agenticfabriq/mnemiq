"""Live: mnemiq's checks of what Superset would run (`executed.check_executed`, `executed.check_tables_read`), held
against what a real Superset 7.0.0rc2 answers: its own dry run (`execute_sql` with `dry_run`) and the extension's own
`table_rules` and `tables_read`, with a row rule in place.

The adapter makes this check on either engine; Superset mode on Oracle is checked live against an Oracle database in
its own task. Here the database behind Superset is the live suite's PostgreSQL one, so the check reads what Superset
answers in PostgreSQL's dialect: the mechanism, proved against the real Superset rather than against fixtures, and the
adapter, which sends a statement only where Superset reads it as mnemiq does. `policy` carries west's Regular row rule
(`setup_superset.py`), which Superset applies to west and not to analyst.
"""

from __future__ import annotations

import json

import pytest

from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.client import DelegatedToken, SupersetMcp
from mnemiq.superset.executed import check_executed, check_tables_read, executed_sql, physical_reads
from mnemiq.superset.extension import TOOL_PREFIX, table_rules_apply, tables_read
from mnemiq.superset.names import RefusedStatement
from mnemiq.superset.payload import check_execute_response

pytestmark = pytest.mark.integration

SCHEMA = "public"
STATEMENT = "SELECT p.region, COUNT(*) AS n FROM policy p GROUP BY p.region"
# A table read under its name and qualified by it in upper case, which PostgreSQL reads as policy.
STRANDED = "SELECT POLICY.region, COUNT(*) AS n FROM POLICY GROUP BY POLICY.region"


def observe(test: str, **facts) -> None:
    print(f"OBSERVED {test} {json.dumps(facts, default=str, sort_keys=True)}")


def _client(live, username: str) -> SupersetMcp:
    """An MCP client carrying an ask token for `username`, as a person's request through mnemiq does."""
    return SupersetMcp(live.mcp_url, DelegatedToken(live.token(username)), timeout_s=90)


def _request(live, sql: str, **more) -> dict:
    return {"database_id": live.database_id, "sql": sql, "schema": SCHEMA, "timeout": 30, **more}


def _executed(live, client: SupersetMcp, sql: str, **more) -> str:
    """The statement Superset's dry run says it would run for `sql`, asked as `client`'s person."""
    payload = client.call("execute_sql", _request(live, sql, dry_run=True, **more))
    check_execute_response(payload)
    return executed_sql(payload)


def _rules(live, client: SupersetMcp, sql: str) -> dict[str, bool | None]:
    """Whether a row rule applies to `client`'s person on each table `sql` reads, as the extension answers it."""
    read = physical_reads(sql, dialect="postgres")
    answers = table_rules_apply(client, database_id=live.database_id, schema=SCHEMA,
                                tables=[name for _, _, name in read.values()])
    return {key: answers.get(name) for key, (_, _, name) in read.items()}


def test_supersets_own_wrap_passes_and_a_ruled_table_left_bare_is_refused(live):
    """west's dry run wraps `policy` in a subquery carrying west's rule, and `table_rules` says a rule applies to west
    on it: the check passes. analyst's dry run leaves `policy` bare, and `table_rules` says no rule applies to
    analyst: the check passes too. analyst's bare statement held to west's rules is refused, naming the table."""
    west, analyst = _client(live, "west"), _client(live, "analyst")
    ruled, bare = _executed(live, west, STATEMENT), _executed(live, analyst, STATEMENT)
    west_rules, analyst_rules = _rules(live, west, STATEMENT), _rules(live, analyst, STATEMENT)
    assert west_rules == {"policy": True} and analyst_rules == {"policy": False}, (west_rules, analyst_rules)
    assert ruled != bare and "FROM (" in " ".join(ruled.split()), ruled
    check_executed(STATEMENT, ruled, rules=west_rules, dialect="postgres")
    check_executed(STATEMENT, bare, rules=analyst_rules, dialect="postgres")
    with pytest.raises(RefusedStatement, match="could not confirm for policy"):
        check_executed(STATEMENT, bare, rules=west_rules, dialect="postgres")
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        check_executed(STATEMENT.replace("COUNT(*)", "COUNT(p.id)"), ruled, rules=west_rules, dialect="postgres")
    observe("wrap", west=" ".join(ruled.split()), analyst=" ".join(bare.split()), west_rules=west_rules,
            analyst_rules=analyst_rules)


def test_supersets_limit_is_excepted_only_where_one_is_asked(live):
    """A dry run asked with `limit` puts Superset's limit in place of the statement's: the check reads the two alike
    when the call asks that limit, and refuses them when it asks none or fewer rows."""
    west = _client(live, "west")
    sql = f"{STATEMENT} ORDER BY p.region LIMIT 100"
    limited = _executed(live, west, sql, limit=5)
    assert "LIMIT 5" in limited, limited
    rules = _rules(live, west, sql)
    check_executed(sql, limited, rules=rules, dialect="postgres", limit=5)
    with pytest.raises(RefusedStatement, match="Superset would run a different statement"):
        check_executed(sql, limited, rules=rules, dialect="postgres")
    with pytest.raises(RefusedStatement, match="row limit"):
        check_executed(sql, limited, rules=rules, dialect="postgres", limit=4)
    observe("limit", limited=" ".join(limited.split()))


def test_a_qualifier_naming_no_source_in_what_superset_would_run_is_refused(live):
    """mnemiq refuses a statement whose qualifier names no source of its query in the SQL Superset would run: here
    the SQL Superset would run for west. Run so, PostgreSQL itself rejects it, so the refusal is no false alarm; for
    analyst, whom no rule narrows, the statement passes and runs."""
    west, analyst = _client(live, "west"), _client(live, "analyst")
    ruled = _executed(live, west, STRANDED)
    assert '"POLICY"' in ruled, ruled
    with pytest.raises(RefusedStatement, match=r"qualified by a name that is no one table or subquery"):
        check_executed(STRANDED, ruled, rules=_rules(live, west, STRANDED), dialect="postgres")
    ran = west.call("execute_sql", _request(live, STRANDED))
    assert ran.get("success") is False, ran
    bare = _executed(live, analyst, STRANDED)
    check_executed(STRANDED, bare, rules=_rules(live, analyst, STRANDED), dialect="postgres")
    assert analyst.call("execute_sql", _request(live, STRANDED)).get("success") is True
    observe("stranded", west=" ".join(ruled.split()), west_ran=ran.get("error_type"))


def _read(live, client: SupersetMcp, sql: str):
    return tables_read(client, database_id=live.database_id, schema=SCHEMA, sql=sql)


def _catalog(live) -> str | None:
    """The catalog Superset qualifies an unqualified table by on the live database: its default, as the tool answers
    it for one table."""
    [(catalog, _, _)] = _read(live, _client(live, "analyst"), "SELECT 1 FROM policy").tables
    return catalog


def _everywhere(sql: str) -> dict[str, bool]:
    return dict.fromkeys(physical_reads(sql, dialect="postgres"), True)


@pytest.mark.parametrize(("sql", "tables"), [
    ("SELECT p.id FROM policy p JOIN party y ON y.id = p.id", {"policy", "party"}),
    ('WITH recent AS (SELECT id FROM policy) SELECT r.id FROM recent r JOIN "Policy Lines" l ON l.policy_id = r.id',
     {"policy", "Policy Lines"}),
    ("SELECT y.id FROM party y WHERE y.id IN (SELECT p.id FROM public.policy p)", {"party", "policy"}),
    ("SELECT a.id FROM policy a JOIN policy b ON b.id = a.id + 1 WHERE a.id IN (SELECT c.id FROM policy c)",
     {"policy"}),
], ids=["a join", "a CTE", "a subquery", "one table at three places"])
def test_tables_read_answers_the_tables_supersets_access_check_reads(live, sql, tables):
    """The extension's `tables_read`, asked as analyst (whom no rule narrows), answers the tables Superset's own access
    check reads in a join, a CTE (its name never a table), a subquery and one table read at three places, each in the
    schema asked or its own, with the database's default catalog; and its rendering of the statement with the
    placeholder rule on every one of them, each place a table is read wrapped. mnemiq's checks pass both, and refuse
    when a table is held out, or one place a table is read is left unwrapped."""
    analyst = _client(live, "analyst")
    read = _read(live, analyst, sql)
    catalog = _catalog(live)
    assert read.tables == frozenset((catalog, SCHEMA, name) for name in tables), read
    check_tables_read(sql, read.tables, schema=SCHEMA, dialect="postgres")
    with pytest.raises(RefusedStatement, match="could not confirm for"):
        check_tables_read(sql, frozenset(t for t in read.tables if t[2] != "policy"), schema=SCHEMA,
                          dialect="postgres")
    assert "1 = 1" in read.ruled and "region" not in read.ruled, read.ruled
    check_executed(sql, read.ruled, rules=_everywhere(sql), dialect="postgres")
    observe("tables_read", sql=sql, read=sorted(read.tables, key=str), ruled=" ".join(read.ruled.split()))


def test_one_place_left_unwrapped_in_supersets_rendering_is_refused(live):
    """Superset's own rendering of a statement reading `policy` at two places, with one of the wraps taken out:
    refused, naming the table."""
    sql = "SELECT a.id FROM policy a JOIN policy b ON b.id = a.id + 1"
    ruled = _read(live, _client(live, "analyst"), sql).ruled
    wrapped = " ".join(ruled.split())
    assert wrapped.count("1 = 1") == 2, wrapped
    one = wrapped.replace("JOIN ( SELECT * FROM policy WHERE 1 = 1 ) AS b", "JOIN policy AS b")
    assert one != wrapped, wrapped
    with pytest.raises(RefusedStatement, match="could not confirm for policy"):
        check_executed(sql, one, rules=_everywhere(sql), dialect="postgres")


def test_tables_read_of_text_superset_cannot_read_as_one_statement_is_unreadable(live):
    """Two statements, a text Superset cannot parse, and a text holding a template marker anywhere (never rendered)
    are each answered unreadable, and mnemiq's client reads that as cannot tell."""
    analyst = _client(live, "analyst")
    for sql in ("SELECT 1 FROM policy; SELECT 1 FROM party", "SELEC nothing FROM (",
                "SELECT 1 FROM {{ 'policy' }}", "SELECT 1 FROM policy WHERE region = '{% raw %}x{% endraw %}'",
                "SELECT 1 FROM policy /* {# note #} */"):
        assert analyst.call(TOOL_PREFIX + "tables_read", {"database_id": live.database_id, "schema": SCHEMA,
                                                          "sql": sql}) == {"unreadable": True}
        assert _read(live, analyst, sql) is None
    assert analyst.call(TOOL_PREFIX + "tables_read", {"database_id": 2_000_000_000, "schema": SCHEMA,
                                                      "sql": "SELECT 1 FROM policy"}) == {"not_found": "database"}


# ---------------------------------------------------------------- the adapter, as a request sends a statement


def _adapter(live, username: str) -> SupersetSqlAdapter:
    """The adapter a request of `username`'s runs on, on the live PostgreSQL database."""
    return SupersetSqlAdapter(_client(live, username), database_id=live.database_id, schema=SCHEMA,
                              dialect="postgres")


def test_a_statement_superset_reads_as_mnemiq_does_runs_under_wests_rule(live, recorder):
    """A CTE and the table it reads, which Superset reads as mnemiq does, through the adapter a request sends it on:
    west's statement is checked (`tables_read`, the dry run) and then run, under west's rule: west's rows alone."""
    sql = "WITH p AS (SELECT region FROM policy) SELECT region, COUNT(*) AS n FROM p GROUP BY region"
    mark = recorder.mark()
    rows = _adapter(live, "west").execute_arrow(sql).to_pylist()
    tools = [call.tool if not call.request.get("dry_run") else "dry run" for call in recorder.since(mark)]
    assert tools == [TOOL_PREFIX + "table_rules", TOOL_PREFIX + "tables_read", "dry run", "execute_sql"], tools
    assert [row["region"] for row in rows] == ["west"], rows
    observe("read_alike", rows=rows)

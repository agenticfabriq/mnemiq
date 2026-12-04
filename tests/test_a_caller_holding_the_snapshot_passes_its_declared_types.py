"""Each caller that decides a statement while holding the snapshot passes the snapshot's declared column types: the
write path (`Runtime.write`), the enrichment examples' validation (`enrich_examples`) and the agent's probe for a
missing value (`Reach.types`). The deciders read them, among other things, to tell which columns a qualified name may
read a field of (`guard.qualify_bound`); without them every such column is read as one that may."""
from __future__ import annotations

from types import SimpleNamespace

import mnemiq.enrichment.examples as examples
import mnemiq.runtime as runtime_module
from mnemiq.agent.loop import Agent
from mnemiq.authz.grants import GrantSet
from mnemiq.contract import Column, IdentityContext, Snapshot
from mnemiq.enrichment.examples import FakeExampleGenerator, enrich_examples
from mnemiq.runtime import Runtime
from mnemiq.sql.schema import column_types
from tests.test_examples import _Adapter as _ExamplesAdapter

SNAPSHOT = Snapshot(version="v1", source_id="s", created_at="t", columns=[
    Column(id="claim.id", object_id="claim", name="id", data_type="BIGINT"),
    Column(id="claim.attrs", object_id="claim", name="attrs", data_type="STRUCT(k INTEGER)"),
    Column(id="scratch.id", object_id="scratch", name="id", data_type="BIGINT"),
])


def _capturing(real, seen):
    def capture(*args, **kwargs):
        seen.append(kwargs.get("types"))
        return real(*args, **kwargs)
    return capture


def test_the_enrichment_examples_are_decided_with_the_declared_types(monkeypatch):
    seen: list = []
    monkeypatch.setattr(examples, "decide", _capturing(examples.decide, seen))
    gen = FakeExampleGenerator({"claim": [{"question": "q", "sql": "SELECT count(id) AS n FROM claim"}]})
    enrich_examples(SNAPSHOT, gen, _ExamplesAdapter(), dialect="duckdb")
    assert seen == [column_types(SNAPSHOT)], seen


def test_a_write_is_decided_with_the_declared_types(monkeypatch):
    seen: list = []
    monkeypatch.setattr(runtime_module, "decide_write", _capturing(runtime_module.decide_write, seen))

    class _Authz:
        def grants_for(self, _identity):
            return GrantSet(frozenset({"claim", "scratch"}), writable=frozenset({"scratch"}))

    class _Adapter:
        dialect = "duckdb"

        def execute(self, sql):
            return [] if sql.startswith("EXPLAIN") else [(1,)]

    runtime = Runtime(con=None, snapshot=SNAPSHOT, adapter=_Adapter(), agent=None, embedder=None, authz=_Authz(),
                      settings=SimpleNamespace(write_enabled=True, source_id="s"))
    runtime.write("INSERT INTO scratch (id) SELECT id FROM claim",
                  IdentityContext(tenant_id="t", principal_id="u", roles=["analyst"]))
    assert seen == [column_types(SNAPSHOT)], seen


def test_the_agent_s_probe_reach_carries_the_declared_types():
    agent = SimpleNamespace(adapter=None, dialect="duckdb")
    reach = Agent._reach(agent, SimpleNamespace(cards=[]), SNAPSHOT, GrantSet(frozenset({"claim"})))
    assert reach.types == column_types(SNAPSHOT), reach


def test_the_agent_s_probe_is_decided_with_the_reach_s_types(monkeypatch):
    import mnemiq.agent.loop as loop

    seen: list = []
    monkeypatch.setattr(loop, "decide", _capturing(loop.decide, seen))

    def located(grounding, candidates, locate, in_index, limit):
        locate("claim", "id", "1")
        return grounding

    monkeypatch.setattr(loop, "locate_elsewhere", located)
    agent = SimpleNamespace(adapter=None, dialect="duckdb", values=None)
    reach = Agent._reach(agent, SimpleNamespace(cards=[]), SNAPSHOT, GrantSet(frozenset({"claim"})))
    Agent._located(agent, object(), SimpleNamespace(tables=["claim"]), lambda: reach, lambda *a: None, {})
    assert seen == [column_types(SNAPSHOT)], seen


def test_a_write_s_query_is_qualified_by_the_declared_types():
    # `scratch`'s VARCHAR column `l` holds no fields, so `l.amount` in the subquery reads line_item or fails; with no
    # recorded type it may, and line_item is renamed apart, `amount` read by its new name.
    from mnemiq.sql.decide_write import decide_write
    from mnemiq.sql.policy import AccessPolicy
    from mnemiq.sql.verdict import ApprovedWrite

    schema = {"scratch": {"id", "l"}, "line_item": {"id", "amount"}}
    sql = "INSERT INTO scratch (id) SELECT (SELECT max(amount) FROM line_item l) FROM scratch"
    grants = GrantSet(frozenset(schema), writable=frozenset({"scratch"}))

    def decided(types):
        return decide_write(sql, schema, grants, policy=AccessPolicy(policy_schema=schema), dialect="duckdb",
                            target="duckdb", writes_enabled=True, types=types)

    approved = decided({"scratch": {"l": "VARCHAR"}})
    assert isinstance(approved, ApprovedWrite) and "(SELECT MAX(l.amount) FROM line_item AS l)" in approved.target_sql, \
        approved
    renamed = decided(None)
    assert isinstance(renamed, ApprovedWrite) and "MAX(mnemiq_alias.amount)" in renamed.target_sql, renamed

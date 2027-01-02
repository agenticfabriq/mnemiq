from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from mnemiq.contract import Example, Snapshot
from mnemiq.enrichment.pipeline import content_version
from mnemiq.enrichment.prompts import PERSONA
from mnemiq.enrichment.proposals import _clean_text, _extract_json
from mnemiq.execute.runner import ExecutionError, run
from mnemiq.semantic.cards import build_cards
from mnemiq.sql.decide import decide
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.fanout_check import key_facts
from mnemiq.sql.schema import column_types
from mnemiq.sql.verdict import Approved

_MAX_QUESTION = 300


@dataclass
class ExampleProposal:
    question: str
    sql: str


def parse_examples(raw: str) -> list[ExampleProposal]:
    """Read a list of {question, sql}. Never raises; drops malformed items."""
    payload = _extract_json(raw)
    items = payload.get("examples") if isinstance(payload, dict) else None
    out: list[ExampleProposal] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if not isinstance(item, dict):
            continue
        q = _clean_text(item.get("question"), _MAX_QUESTION)
        sql = item.get("sql")
        if q and isinstance(sql, str) and sql.strip():
            out.append(ExampleProposal(question=q, sql=sql.strip()))
    return out


def _example_system_prompt(dialect: str) -> str:
    return f"""{PERSONA}

You are given one table's card (columns, structural facts, relationships). Propose realistic
analyst questions and the {dialect} SELECT that answers each, using ONLY the columns on the
card (you may join to the related tables it lists). Prefer questions that exercise the grain,
the canonical measures, and the joins.

Return ONLY a JSON object, no prose:
{{"examples": [{{"question": "<natural language>", "sql": "<a {dialect} SELECT>"}}]}}"""


class ExampleGenerator(Protocol):
    def propose(self, table: str, card_text: str, dialect: str) -> list[ExampleProposal]: ...


class LLMExampleGenerator:
    def __init__(self, client, n: int = 5, max_tokens: int = 3000) -> None:
        self._client = client
        self._n = n
        self._max_tokens = max_tokens

    def propose(self, table: str, card_text: str, dialect: str) -> list[ExampleProposal]:
        # The card is engine-built; pass it through with structure intact (do NOT sanitize-flatten
        # it -- that would collapse newlines). The decider screens the OUTPUT SQL (closed-world +
        # execute + rows>0), so a tenant-name injection in the card cannot produce a surviving
        # example -- the same "the screen is the guarantee" model as every other phase.
        user = f"{card_text}\n\nPropose up to {self._n} (question, SQL) pairs as JSON."
        raw = self._client.complete(_example_system_prompt(dialect), user, max_tokens=self._max_tokens)
        return parse_examples(raw)


class FakeExampleGenerator:
    def __init__(self, replies: dict[str, list[dict]] | None = None) -> None:
        self._replies = replies or {}
        self.calls: list[str] = []

    def propose(self, table: str, card_text: str, dialect: str) -> list[ExampleProposal]:
        self.calls.append(table)
        return parse_examples(json.dumps({"examples": self._replies.get(table, [])}))


def _visible_for(snapshot: Snapshot, table: str) -> dict[str, set[str]]:
    by_table: dict[str, set[str]] = {}
    for c in snapshot.columns:
        by_table.setdefault(c.object_id, set()).add(c.name)
    related = {rel.to for rel in snapshot.relationships if rel.from_ == table}
    related |= {rel.from_ for rel in snapshot.relationships if rel.to == table}
    visible = {table: by_table.get(table, set())}
    for r in related:
        if r in by_table:
            visible[r] = by_table[r]
    return visible


def enrich_examples(
    snapshot: Snapshot, generator: ExampleGenerator, adapter, dialect: str = "duckdb",
    per_table: int = 3, *, guard_fanout: bool | None = False,
) -> Snapshot:
    """Third LLM phase: verified worked examples. Keeps only decider-approved, executed,
    rows>0 pairs. Fail-soft per table; re-versions.

    `guard_fanout` screens proposals with the fan-out check (M109). A kept example is shown to
    the model as a verified pattern, so without it an inflated query the guard would refuse at ask
    time was taught as one. Auto (None) always screens here, unlike `plan_query`, which leaves an
    older snapshot unguarded (`guard_on`): dropping an example costs nothing a refusal would.
    """
    cards = {c.object_id: c.text for c in build_cards(snapshot)}
    # Auto (None) screens whatever the snapshot's partitions: a missing partition fact can only
    # drop a valid current-row example, never keep an inflated one, and a dropped example costs
    # nothing an ask-time refusal would. `guard_on` is for questions, where a refusal does cost.
    keys = key_facts(snapshot) if guard_fanout is not False else None
    types = column_types(snapshot)

    kept: list[Example] = []
    for table in cards:
        visible = _visible_for(snapshot, table)
        try:
            proposals = generator.propose(table, cards[table], dialect)
        except Exception:
            continue  # fail-soft
        n = 0
        for p in proposals:
            if n >= per_table:
                break
            # Each table it may read is listed whole, which the decider is told by a policy that rules nothing.
            verdict = decide(p.sql, visible, adapter=adapter, dialect=dialect, target=dialect,
                             policy=AccessPolicy(policy_schema=visible), keys=keys, types=types)
            if not isinstance(verdict, Approved):
                continue
            try:
                result = run(adapter, verdict.target_sql)
            except ExecutionError:
                continue
            if result.table.num_rows <= 0:
                continue
            kept.append(Example(question=p.question, sql=verdict.plan_sql,
                                tables=verdict.tables, object_id=table))
            n += 1

    supplied = [example for example in snapshot.examples if example.source]  # a person's own, never this phase's to replace
    enriched = snapshot.model_copy(update={"examples": [*supplied, *kept]}, deep=True)
    enriched.version = content_version(enriched)
    return enriched

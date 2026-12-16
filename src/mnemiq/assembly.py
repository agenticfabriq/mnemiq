"""The one place the LLM-facing component kit is assembled.

build_runtime (product) and eval's build_engine wrap this same kit with different policy:
cache tier, verifier, authz, and index provisioning stay wrapper-owned on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

from mnemiq.agent.synthesize import LLMSynthesizer
from mnemiq.config import Settings
from mnemiq.execute.select import LLMSelector
from mnemiq.generate.correct import LLMCorrector
from mnemiq.generate.generator import LLMGenerator
from mnemiq.llm.client import LLMClient
from mnemiq.semantic.fit import PromptFitter, fitter_for
from mnemiq.semantic.values import NoValueIndex, ValueIndex
from mnemiq.superset.chart_change import LLMChangeInterpreter
from mnemiq.superset.intent import LLMIntentReader
from mnemiq.superset.planner import LLMPlanner


@dataclass(frozen=True)
class Components:
    client: LLMClient
    generator: LLMGenerator
    synthesizer: LLMSynthesizer
    corrector: LLMCorrector
    values: ValueIndex | NoValueIndex
    selector: LLMSelector
    # Both doors fit the packet to the window with this one (M127), so the eval measures the
    # prompt the product sends.
    fitter: PromptFitter
    # Superset mode's dashboard planner, on the profile's own client, so a build is planned by the
    # model of the profile it was asked under. Nothing calls it outside a build.
    planner: LLMPlanner
    # Superset mode's reader of a change asked of a dashboard by chat, on the same client.
    interpreter: LLMChangeInterpreter
    # Superset mode's intent step, routing a conversation's message to an ask, a build or a change, on the same client.
    intent: LLMIntentReader


def build_components(settings: Settings, adapter, con, *, source_id: str | None = None) -> Components:
    client = LLMClient(settings)
    # Generate in the dialect the source executes, so generation, parsing, and execution stay
    # on one dialect and no cross-dialect transpile gap can bite.
    # Each keyword named, not spread from `writer_style`: the M35 scan holds every construction site to naming
    # `declare_assumed_terms` itself, and `test_writer_reasoning_and_rules` holds these to `writer_style`'s reading.
    generator = LLMGenerator(client, dialect=getattr(adapter, "dialect", "duckdb"),
                             guided_sql=settings.guided_sql, assertive=settings.assertive_sql,
                             declare_assumed_terms=settings.guard_undefined_terms,
                             temperature=settings.writer_temperature, layout=settings.prompt_layout,
                             reasoning=settings.writer_reasoning, rules=settings.writer_rules)
    return Components(client=client, generator=generator, synthesizer=LLMSynthesizer(client, markdown=settings.answer_markdown),
                      # The served source's values alone: a store can hold other sources' rows (`ValueIndex`).
                      corrector=LLMCorrector(client), values=ValueIndex(con, source_id=source_id),
                      selector=LLMSelector(client),
                      fitter=fitter_for(settings, getattr(adapter, "dialect", "duckdb")),
                      planner=LLMPlanner(client), interpreter=LLMChangeInterpreter(client),
                      intent=LLMIntentReader(client))

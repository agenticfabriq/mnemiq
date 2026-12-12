"""AgentAnswer -> wire dict. Shared by /v1/ask and the SSE CUSTOM event."""

from __future__ import annotations

from mnemiq.agent.loop import AgentAnswer


# M89. NOT the confidence and NOT the layer name -- both stay withheld, and the argument for
# withholding them is untouched: a bare "0.62" beside an answer reads as an accuracy claim we have
# not earned, and a layer name means nothing without it. What ships is the one thing that is
# meaningful with no score attached and that a reader is worse off not knowing -- WHAT KIND of
# check ran, if any.
#
# Graded, not boolean, because "checked" would collapse two very different guarantees. `instant`
# runs the deterministic net only, which declines an empty or null result it cannot ground and
# never reads whether the answer is RIGHT; `thinking` -- the default mode -- and `deep` add the
# judge (`agent/modes.py`). Serialising a net-only answer identically to a judge-approved one would
# make exactly the accuracy claim the withheld confidence exists to refuse, and so would a judged
# answer whose judge could not be reached, hence `unavailable`.
_VERIFIED_STATE = {
    "judge": "judged",                  # a judge scored this answer
    "judge_unavailable": "unavailable",  # a judge was configured and could not be reached
    "sanity": "basic",                  # deterministic net only; says nothing about correctness
    "grounding": "basic",
    "pass": "basic",
}


def verified_state(layer: str | None) -> str | None:
    """What kind of verification this answer actually received, for the wire.

    `None` means NO verifier read produced a stamp, and it has several causes that a client must
    not conflate with "this mode does not verify": a deferral raised before verification, an
    execution failure, and a mode with no verifier all leave the field unset because the verifier
    never saw a table.

    FAILS CLOSED on an unrecognised layer, to `"unknown"` and NOT to `"unavailable"`. The layer
    vocabulary is a comment, not a type, so a future layer meaning "no judgement happened" -- the
    shape `judge_unavailable` itself had before it existed -- must not ship as though it were a
    check; defaulting to a check is how M89 stayed invisible. But `"unavailable"` means one
    specific thing an operator may page on, a judge that could not be reached, and folding an
    unrecognised layer into it buys a false outage signal. `"unknown"` says the true thing: this
    engine emitted a verification state this serializer has not been taught.
    """
    if layer is None:
        return None
    return _VERIFIED_STATE.get(layer, "unknown")


def _preview(p) -> dict | None:
    return ({"columns": p.columns, "rows": p.rows, "row_count": p.row_count,
             "truncated": p.truncated, "capped": p.capped} if p else None)


def _narrowed(t) -> list | None:
    # `null` distinguishes "not evaluated" from the `[]` that claims nothing was narrowed.
    return [n.model_dump() for n in t.narrowed] if t and t.narrowed is not None else None


def _lineage(t) -> dict | None:
    return ({"tables": list(t.tables_used),
             "completeness": t.lineage_completeness,
             "unresolved": list(t.lineage_unresolved),
             "reasons": list(t.lineage_reasons)} if t else None)


def result_payload(event: dict) -> dict:
    """The verified rows, sent before the prose (`progress.result_ready`).

    What the final answer will say about those rows, from the same trace and preview and through the same helpers, so
    the early rows and the answer cannot differ: the SQL as asked (M51), the tables and their lineage (M56), what a
    policy narrowed, the preview, and the governed notes the answer appends after its sentence, as a list."""
    t, p = event["trace"], event["preview"]
    return {
        "sql": t.asked_sql,
        "tables_used": list(t.tables_used),
        "lineage": _lineage(t),
        "narrowed": _narrowed(t),
        "preview": _preview(p),
        "notes": list(event["notes"]),
        "rows_ms": t.timing.get("rows_ms"),
    }


def answer_payload(ans: AgentAnswer) -> dict:
    t = ans.trace
    p = ans.preview
    return {
        "answer": ans.answer,
        "deferred": ans.deferred,
        # M14: M6 made `failed` a terminal state of its own, so a source outage carries
        # deferred=False. Without these two keys it went out looking like a successful answer --
        # worse than the conflation M6 removed. `reason_code` is spelled the way MCP spells it:
        # one name across three surfaces, and `deferral_reason` would be wrong anyway, since
        # EXECUTION_FAILED is not a deferral.
        "failed": ans.failed,
        "reason_code": str(ans.reason_code) if ans.reason_code else None,
        "mode": ans.mode,
        "profile": ans.profile,
        "profile_version": ans.profile_version,
        "model": ans.model,
        "engine_commit": ans.engine_commit,
        "grant_fingerprint": ans.grant_fingerprint,
        "cached": ans.cached,
        "agreement": ans.agreement,
        "verified": verified_state(ans.verify_layer),
        "judge_engaged": ans.judge_engaged,
        "judge_override": ans.judge_override,
        # M11. `judge_engaged` alone says the judge was ASKED, and the selector fails closed
        # to the majority vote, so a client reading the pair could not tell an outage from a
        # judge that agreed. The fallback is the product decision and is unchanged; what
        # ships now is whether a judgement actually happened.
        "judge_fell_back": ans.judge_fell_back,
        "candidates_executed": ans.candidates_executed,
        # M33: what the mode actually spent. Without these, `instant` and `thinking` are
        # indistinguishable on a question that succeeds first time -- which is most of them.
        "attempts": ans.attempts,
        "corrected": ans.corrected,
        # The ranges the decider moved from a bare date's midnight to the next day, so a client can
        # tell the SQL shown from the SQL the model wrote. None where no decision was made.
        "day_bounds_closed": ans.day_bounds_closed,
        # M51: the statement as asked. The executed one carries a row policy's own predicate --
        # under an entitlements filter, a table and literals this caller is never granted -- and
        # stays in the audit trace. `narrowed`, below, says whether the policy changed anything.
        "sql": t.asked_sql if t else None,
        "tables_used": list(t.tables_used) if t else None,
        # M56: the list never ships without the marker. A bare `tables_used` is the misleading
        # artifact this engine now refuses to produce -- `[]` reads as "nothing was read" where
        # the truth may be "read through a function we could not classify". Emitting the list
        # here and the marker only in the Verity trace would have recreated it on the two
        # surfaces a customer actually reads.
        "lineage": _lineage(t),
        # Structured beside the sentence that is already in `answer`.
        "narrowed": _narrowed(t),
        "enrichment_version": t.enrichment_version if t else None,
        "timing": t.timing if t else None,
        "preview": _preview(p),
        "prose_failed": ans.prose_failed,
        # The metrics the answer was computed from by their own definitions, each certified or imported, and, where a
        # metric was in reach but the writer answered, why (`mnemiq.metrics`).
        "metrics": metric_uses(ans),
        "metric_fallback": ans.metric_fallback,
        # The snapshot the answer came from, which a follow-up's history echoes so the engine can vouch for a turn
        # computed from a metric (`agent.history.vouched_history`).
        "snapshot_version": ans.snapshot_version,
        "metric_dependencies": list(ans.metric_dependencies),
    }


def metric_uses(ans: AgentAnswer) -> list[dict]:
    """The answer's metrics as every surface shows them, one derivation for all."""
    return [{"id": use.id, "provenance": use.provenance} for use in ans.metrics]


def write_payload(res) -> dict:
    """A governed write's result, as a caller is shown it -- one shape for MCP `db_write` and
    `mnemiq write --json`, so the two cannot drift (the read path shares `answer_payload` for the
    same reason).

    Named fields, never the whole `WriteResult`: it also carries `plan_sql` and `target_sql`, the
    write as EXECUTED, which under a row policy names the policy's own tables and literals (M51;
    Codex's review of #122 found the CLI dumping both). `sql` is the statement as asked.
    `narrowed` beside `rows_affected`, which is exactly where an agent needs it: 3 of 47 deleted
    reads as success without it; `null` means the decision was not evaluated.
    """
    return {
        "approved": res.approved,
        "target": res.target,
        "rows_affected": res.rows_affected,
        "refusal": res.refusal,
        "sql": res.asked_sql,
        "narrowed": ([{"object": n.object, "rows": n.rows, "columns": n.columns}
                      for n in res.narrowed] if res.narrowed is not None else None),
    }

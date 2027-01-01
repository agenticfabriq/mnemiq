"""Will the largest generation prompt fit the server's context window? (M119, part 3)

The per-call cut check refuses an answer built on a prompt the server cut, and vLLM refuses a
prompt plus reply budget longer than `--max-model-len` outright. Both are right, and both surface
one question at a time, after the work. This asks once, at boot: the largest prompt this store can
produce, plus the room the generator is given to reply in, against the window.

"Largest" is built with the real formatter, for one identity at a time, from the parts that do not
depend on the question: the `retrieval_k` granted tables that bring the most into a prompt -- card
rendered under that identity's access policy (denied columns gone, masked ones carrying their mask
note), facts, and the definitions and certified measures bound to it -- with a definition shared by
two of them counted with each, and a section they leave empty given one item from a granted table
that fills it; the `retrieval_k` permitted worked examples that add the most once rendered, and as many
permitted corrections as a question is shown, where the deployment shows any; the longest strategy's
system prompt. The question is an allowance, not text: MNEMIQ_MAX_QUESTION_CHARS
tokens, because the agent declines a longer question (M147) and a byte-level tokenizer spends at most
one token on an ASCII character.
Left out, because they depend on the question: the code vocabulary for its columns, glossary terms
it happens to name, and the conversation history.

Per identity, because the prompt is sent to the model server to be counted, and the server must see
nothing it would not see from that identity's own questions: a worst case over metadata no one is
shown -- a PII column's description, a denied table -- would be a disclosure the boot check made by
itself. Each role the access policy declares is measured locally (the configured identity, where
the provider cannot list its roles), and only the heaviest is counted on the server.

Longest by bytes (`byte_bound`), then counted in tokens -- not longest in tokens. Bytes already
weigh non-Latin text by what it costs, but a set of tables shorter in bytes and denser in tokens
(long digit-heavy identifiers) can still count more than the one measured, as can a non-ASCII
question against its allowance, and counting every candidate would cost a server round trip per
table at boot. So a warning means the measured parts do not fit, and a
"fits" close to the window is not a promise: leave headroom.

Counted by the server where it can count: vLLM's `/tokenize` returns the count, chat template
included, and `max_model_len` in one call; llama.cpp's server renders the chat with
`/apply-template`, counts it with `/tokenize` and reports one request's window in `/props`
(`count_on_server`). Otherwise the window is `MNEMIQ_LLM_CONTEXT_WINDOW`, as
declared, and the count a bound: the prompt's UTF-8 bytes plus room for the chat template
(`byte_bound`), since a byte-level tokenizer spends at most a token a byte. It errs long -- at least
2.5 times for English prose (the fewest characters a token measured was 2.56; typical prose is near
4) -- so without a count the check warns early rather than late. (It was 2.5 characters a token until M127: an estimate, which a
digit-heavy or non-Latin prompt can beat, where the fit needs a bound.)
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, replace
from itertools import islice

import httpx

from mnemiq import http_logs
from mnemiq.authz.grants import GrantSet, classified_levels
from mnemiq.generate.generator import GENERATOR_MAX_TOKENS
from mnemiq.generate.prompts import system_prompt, user_prompt, writer_style, writer_user_prompt
from mnemiq.llm.client import reasoning_budget
from mnemiq.store.bootstrap import on_a_store_cursor

# Without a server count, a prompt is held to its UTF-8 bytes: a byte-level tokenizer spends at most
# one token a byte, which makes that a bound on the messages, where a characters-per-token ratio is
# only an estimate (Qwen spends a token on each digit; a CJK character is three bytes). The chat
# template adds tokens around the messages; TEMPLATE_ALLOWANCE is room for them -- an allowance, not
# a measurement: a template that injects a long preamble needs the server's count. Both the boot
# check and the fit (M127) use this, so they agree on what fits.
TEMPLATE_ALLOWANCE = 256


def byte_bound(system: str, user: str) -> int:
    return len(system.encode()) + len(user.encode()) + TEMPLATE_ALLOWANCE


# The `/tokenize` call's limits (`count_on_server`). The reply lists every token id, about 7 bytes
# each: some 700 KB for a 100,000-token prompt.
DEADLINE_S = 15.0
MAX_REPLY_BYTES = 8 * 1024 * 1024
_PHASE_TIMEOUT_S = 5.0
# The question's allowance is `settings.max_question_chars` tokens (`question_allowance`): the agent declines a
# longer question (M147), and a byte-level tokenizer spends at most one token on an ASCII character. Added as
# tokens: as text, any filler tokenizes its own way (500 x's are a few). ASCII only: a byte-level tokenizer can
# spend a token per UTF-8 byte, so a question in Chinese or heavy with accents can cost more -- headroom again.


def question_allowance(settings) -> int:
    return settings.max_question_chars


# A retry re-sends the prompt with the database's error and the failed SQL, and the judge adds
# the SQL and a result preview: room the fit (M127) keeps free beyond the reply, and the floor
# test below uses too, so the boot line and the question path agree on what fits. A guess, not a
# measurement: the judge's preview is capped in rows and cell width but not in columns, so a wide
# SELECT * can outgrow it (register M130).
FEEDBACK_ALLOWANCE = 1000


@dataclass(frozen=True)
class WindowReport:
    """`prompt_tokens` is the upper bound; `real_tokens` the deduplicated packet of the same tables,
    one a retrieval can build (None when it could not be counted) -- with the largest examples, the
    longest strategy and a long question, so a question meeting those tables with less still fits.
    Past the window, the bound says a question MAY fail; the real packet says one CAN."""

    prompt_tokens: int
    reply_tokens: int
    window: int | None
    counted_by_server: bool
    cards: int
    real_tokens: int | None = None
    who: str = ""
    # What `prompt_tokens` holds for the question (`question_allowance`), so the sentence names it.
    question_tokens: int = 0
    # The same largest prompt with no column descriptions, measured only when the full one does not
    # fit: what is left once the fit (M127) has withheld every description it can.
    floor_tokens: int | None = None
    # The view the floor was measured for: the heaviest without descriptions, which need not be
    # `who`, the heaviest with them.
    floor_who: str = ""

    @property
    def needed(self) -> int:
        return self.prompt_tokens + self.reply_tokens

    @property
    def fits(self) -> bool | None:
        """None when no window is known: nothing to compare against."""
        return None if self.window is None else self.needed <= self.window

    @property
    def floor_fits(self) -> bool:
        """The full prompt does not fit but the descriptionless one does: questions are answered,
        with fewer descriptions than enrichment wrote."""
        return (self.window is not None and self.floor_tokens is not None
                and self.floor_tokens + self.reply_tokens + FEEDBACK_ALLOWANCE <= self.window)

    @property
    def certain(self) -> bool:
        """A real packet, counted by the server, past the window: a question can fail."""
        return (self.counted_by_server and self.window is not None
                and self.real_tokens is not None
                and self.real_tokens + self.reply_tokens > self.window)

    def sentence(self) -> str:
        count = (f"{self.prompt_tokens:,} tokens, counted by the server" if self.counted_by_server
                 else f"{self.prompt_tokens:,} tokens bounded from its bytes, with allowances for the "
                      "template and the question (the server gave no count, so this errs long)")
        if self.real_tokens is not None and self.real_tokens != self.prompt_tokens:
            count += (f" (an upper bound; a real packet of those tables, each shared definition "
                      f"once, is {self.real_tokens:,})")
        window = ("unknown: the server gave no count (it is neither vLLM nor llama.cpp's server, or it did not answer) "
                  "and MNEMIQ_LLM_CONTEXT_WINDOW is unset"
                  if self.window is None else
                  f"{self.window:,} tokens ({'reported by the server' if self.counted_by_server else 'MNEMIQ_LLM_CONTEXT_WINDOW'})")
        tables = "the table" if self.cards == 1 else f"the {self.cards} tables"
        return (f"{'for ' + self.who + ', ' if self.who else ''}"
                f"the longest generation prompt this store can produce ({tables} "
                f"bringing the most into it, with their definitions, measures and examples, and "
                f"{self.question_tokens:,} tokens for the question) is "
                f"{count}; with the "
                f"generator's {self.reply_tokens:,}-token reply budget it needs {self.needed:,}, and "
                f"the window is {window}")


def everything(snapshot) -> GrantSet:
    """Every table, every PII level cleared: the widest view, for tests and a single-identity store."""
    tables = {b.object_id for b in snapshot.source_bindings} | {c.object_id for c in snapshot.columns}
    return GrantSet(frozenset(tables), pii_clearance=classified_levels(snapshot))


def largest_prompt(con, snapshot, settings, dialect: str,
                   grants: GrantSet | None = None) -> tuple[str, str, int]:
    """(system, user, cards) for the largest prompt the question-independent parts can make."""
    system, bound, _real, cards = largest_prompts(con, snapshot, settings, dialect,
                                                  grants or everything(snapshot))
    return system, bound, cards


def largest_prompts(con, snapshot, settings, dialect: str,
                    grants: GrantSet, describe=None) -> tuple[str, str, str, int]:
    """(system, upper bound, real packet of the same tables, cards), as `grants` may see them.

    As `grants` are shown it, not the snapshot whole: the count sends the prompt to the endpoint, so it is made from what
    a question under those grants could send. Rendered from the snapshot a direct-mode request under them is shown
    (`filtered_scoped`), and with examples drawn only from tables it is not withheld from (`withheld_from`, judged
    against `snapshot` whole), before they are cut to the count.

    `describe` is `build_cards`' own: `lambda table, column: False` gives the floor the fit (M127)
    can bring a prompt down to."""
    from mnemiq.agent.loop import STRATEGIES
    from mnemiq.semantic.cards import build_cards
    from mnemiq.semantic.glossary import select_definitions
    from mnemiq.semantic.measures import (
        certified_dimension_ids, certified_metric_ids, read_raw, select_dimensions, select_metrics,
    )
    from mnemiq.semantic.retrieval import (
        MAX_CORRECTIONS,
        ContextPacket,
        RetrievedCard,
        _attach_facts,
        examples_held,
        known_relationships,
    )

    from mnemiq.semantic.withheld import filtered_scoped, withheld_from
    from mnemiq.sql.policy import build_access_policy

    k = settings.retrieval_k
    withheld = withheld_from(snapshot, grants)  # from the snapshot whole, before it is scoped
    snapshot = filtered_scoped(snapshot, grants, shown=True)
    # The cards retrieval renders for this identity: its tables only, under its column policy.
    rendered = [c for c in build_cards(snapshot, policy=build_access_policy(snapshot, grants),
                                       style=settings.card_style, describe=describe,
                                       dialect=dialect)
                if c.object_id in grants.objects]
    # Every granted table visible, so a definition bound to one inside the k and one outside it
    # still rides in.
    shown = grants

    def packet_for(cards: list) -> ContextPacket:
        _attach_facts(cards, snapshot.table_facts, settings.card_style, grants=shown,
                      columns=snapshot.columns, relationships=known_relationships(snapshot))
        ids = [c.object_id for c in cards]
        return ContextPacket(
            question="", cards=cards, grant_fingerprint="", enrichment_version=None, withheld=withheld,
            # Bound definitions ride with their tables whatever the question says; "" names no term.
            definitions=select_definitions("", snapshot.definitions, shown, ids),
            metrics=select_metrics(ids, snapshot.metrics, shown, columns=snapshot.columns),
            certified_metrics=certified_metric_ids(snapshot),
            certified_dimensions=certified_dimension_ids(snapshot),
            dimensions=select_dimensions(ids, snapshot.dimensions, shown,
                                         columns=snapshot.columns),
        )

    def card(c) -> RetrievedCard:
        return RetrievedCard(object_id=c.object_id, card=c.text, score=0.0)

    singles = {c.object_id: packet_for([card(c)]) for c in rendered}

    def brings(c) -> int:
        """What a table adds to a prompt that already has every section's header: each section it
        fills, rendered twice minus once, which is that section's content without its header."""
        one = singles[c.object_id]
        base = len(user_prompt(one))
        return sum(len(user_prompt(replace(one, **{part: getattr(one, part) * 2}))) - base
                   for part in ("cards", "definitions", "metrics", "dimensions"))

    # Ranked by what each table brings into the prompt, not by its card alone: a narrow table with
    # fifty bound definitions outweighs a wide one with none. Headers are left out of the rank, since
    # the prompt prints each once however many tables fill its section.
    largest = sorted(rendered, key=lambda c: (-brings(c), c.object_id))[:k]
    per_table = [singles[c.object_id] for c in largest]
    # Then an upper bound rather than one real packet. Each chosen table's bound definitions and
    # measures are listed with it, so one bound to two of them appears twice where a real packet
    # lists it once: a real packet of k tables is at most the headers plus the sum of what its
    # tables bring, and these k bring the largest sum. And a section these k leave empty gets one
    # item from a table that fills it, header and all, so a real packet cannot carry a header this
    # one lacks. Exact when nothing is shared and no section is left empty.
    sections = {part: [x for p in per_table for x in getattr(p, part)]
                for part in ("definitions", "metrics", "dimensions")}
    for part, items in sections.items():
        if not items:
            filled = next((getattr(p, part) for p in singles.values() if getattr(p, part)), [])
            items.extend(filled[:1])
    packet = ContextPacket(
        question="", cards=[p.cards[0] for p in per_table], grant_fingerprint="",
        enrichment_version=None, withheld=withheld, certified_metrics=certified_metric_ids(snapshot),
        certified_dimensions=certified_dimension_ids(snapshot), **sections,
    )
    allowed = {table for table in grants.objects if withheld is None or not withheld(table)}
    not_raw = frozenset((c.object_id, c.name) for c in snapshot.columns if not read_raw(c, grants))
    examples = _largest_examples(con, k, allowed, not_raw, examples_held(snapshot, grants, corrections=False))
    corrections = ([] if settings.corrections_min_similarity is None else
                   _largest_examples(con, MAX_CORRECTIONS, allowed, not_raw, examples_held(snapshot, grants, corrections=True),
                                     table="correction"))
    packet.examples, packet.corrections = examples, corrections
    # The same tables as one retrieval can bring them: each shared definition once, nothing
    # borrowed for an empty section -- though still with the largest examples, the longest
    # strategy and a long question. Past the window, a question can fail.
    real = packet_for([card(c) for c in largest])
    real.examples, real.corrections = examples, corrections
    system = max((system_prompt(dialect=dialect, strategy=s, **writer_style(settings))
                  for s in (None, *STRATEGIES)), key=len)
    # Laid out as the writer lays it out (M530); the ranking above compares two renderings of one layout, whose
    # separators cancel.
    layout = settings.prompt_layout
    return system, writer_user_prompt(packet, layout), writer_user_prompt(real, layout), len(packet.cards)


@on_a_store_cursor
def _largest_examples(con, k: int, allowed, not_raw: frozenset[tuple[str, str]], held: frozenset[tuple[str, str]],
                      table: str = "example") -> list:
    """The k examples indexed in `table` that add the most once rendered -- `user_prompt` cuts a question to 300
    characters, so a long question with short SQL can add less than it looks. Every stored example
    is read and rendered twice on each check, which runs at boot and again on every ask that sees a
    snapshot swap: linear in the size of the example store."""
    from mnemiq.contract import Example
    from mnemiq.semantic.retrieval import ContextPacket, _reads_only_raw

    exists = con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = ? "
        "AND table_schema = current_schema() AND table_catalog = current_database()", [table]
    ).fetchone()
    if exists is None:
        return []
    # Only examples retrieval would offer this identity: the served snapshot's (the store holds every source's, and an
    # earlier snapshot's until the next build), owned by a granted table AND touching only
    # granted tables (`_retrieve_examples` checks both; an example's owner can differ from the
    # tables its SQL reads), and reading no column it does not read raw.
    allowed = set(allowed)
    examples = [Example(question=q, sql=s, object_id=o)
                for q, s, t, o in con.execute(
                    f"SELECT question, sql, tables, object_id FROM {table}").fetchall()
                if (q, s) in held and o in allowed and set(json.loads(t)) <= allowed]
    # Measures an example's rendering alone, for no request: nothing to withhold.
    empty = ContextPacket(question="", cards=[], grant_fingerprint="", enrichment_version=None, withheld=None)

    def adds(example) -> int:
        once = len(user_prompt(replace(empty, examples=[example])))
        return len(user_prompt(replace(empty, examples=[example, example]))) - once

    largest = sorted(examples, key=lambda e: (-adds(e), e.question, e.sql))
    return list(islice((example for example in largest if _reads_only_raw(example.sql, not_raw)), k))


def count_on_server(base_url: str, model: str, system: str, user: str,
                    http: httpx.Client | None = None,
                    api_key: str | None = None) -> tuple[int, int] | None:
    """(prompt tokens, window) from the server, or None where it cannot count.

    vLLM first: its `/tokenize` sits at the server root, beside `/v1`, takes the chat messages, so
    the count includes the template the server wraps them in, and returns the count and
    `max_model_len` in one call. Then llama.cpp's server, which answers that body with 200 and an
    empty list (never read as a count of 0): its `/apply-template` renders the chat with the model's
    own template, its `/tokenize` counts that text as a chat is charged (`add_special`: a leading
    BOS the template already wrote is counted twice, so this can be one over, never under), and
    `/props` gives one request's window, a slot's `n_ctx` -- the server's `-c` split across its
    `--parallel` slots. Measured on build b12359: equal to the `prompt_tokens` its chat endpoint
    charged. Each call carries the chat calls' own key, to the host they already send it to
    (redirects stay off): a server behind an authenticating proxy answers a keyless call with 401,
    which would read as no count.

    Bounded overall, not only per phase: httpx's timeout limits each silence, so a proxy dripping a
    byte every few seconds would hold the boot -- or the ask that saw a snapshot swap -- for as long
    as it liked. Every reply is read in chunks against one deadline for all the calls and a size
    cap, and either one reached is no count. What comes before a body -- the DNS lookup, which has
    no timeout, each address tried, the headers -- is bounded by `check_window`, which stops waiting
    at the deadline.
    """
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    client = http or httpx.Client(follow_redirects=False, timeout=_PHASE_TIMEOUT_S)
    http_logs.install()   # httpx logs each request's URL, a password or key in it included: shown as `shown_url` shows it
    started = time.monotonic()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def call(method: str, path: str, body: dict | None = None, params: dict | None = None):
        """The reply's JSON, or None: not 200, past the deadline or the cap, or not JSON."""
        with client.stream(method, f"{root}{path}", json=body, headers=headers, params=params) as resp:
            if resp.status_code != 200:
                return None
            chunks, size = [], 0
            for chunk in resp.iter_bytes():
                size += len(chunk)
                if size > MAX_REPLY_BYTES or time.monotonic() - started > DEADLINE_S:
                    return None
                chunks.append(chunk)
        return json.loads(b"".join(chunks))

    try:
        data = call("POST", "/tokenize", {"model": model, "messages": messages})
        if isinstance(data, dict):
            count, window = data.get("count"), data.get("max_model_len")
            if isinstance(count, int) and isinstance(window, int):
                return count, window
        return _count_on_llama_cpp(call, model, messages)
    except (httpx.HTTPError, ValueError):
        # Down, slow, or answering with something other than JSON (a proxy's catch-all page):
        # none of it is a count, and a declared window can still be checked without one -- an
        # Ollama that is not up yet at boot is exactly who MNEMIQ_LLM_CONTEXT_WINDOW is for.
        return None
    finally:
        if http is None:
            client.close()


def _positive(value) -> int | None:
    """A positive whole number, or None (JSON's `true` is a Python int, and is not one)."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _count_on_llama_cpp(call, model: str, messages: list[dict]) -> tuple[int, int] | None:
    # Every call names the model: a single-model server ignores it, and the router (`--models-dir`) refuses a POST
    # without one and answers `/props` without `?model=` for itself, a window of 0 (Codex review, observed on b12359).
    rendered = call("POST", "/apply-template", {"model": model, "messages": messages})
    prompt = rendered.get("prompt") if isinstance(rendered, dict) else None
    if not isinstance(prompt, str) or not prompt:
        return None
    counted = call("POST", "/tokenize", {"model": model, "content": prompt, "add_special": True, "parse_special": True})
    tokens = counted.get("tokens") if isinstance(counted, dict) else None
    props = call("GET", "/props", params={"model": model}) if isinstance(tokens, list) else None
    settings = props.get("default_generation_settings") if isinstance(props, dict) else None
    window = _positive(settings.get("n_ctx")) if isinstance(settings, dict) else None
    # A templated chat is never empty: no tokens means the server did not count it.
    if not tokens or window is None:
        return None
    return len(tokens), window


def _within_deadline(fn, *args, deadline: float | None = None, **kwargs):
    """`fn`'s result, or None once `deadline` (default DEADLINE_S) has passed -- a wall-clock
    bound on the caller.

    A daemon thread, because nothing in the socket stack can be interrupted from outside: on the
    deadline the caller stops waiting and the thread is left to its own timeouts. It holds nothing
    the caller needs when the caller passed no client of its own, as the runtime does not. Only the
    deadline means "no count": an exception `fn` raised is raised here, so a base URL httpx cannot
    parse still reaches the advisory's "measurement failed" line instead of reading as a server
    with no `/tokenize`.
    """
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["result"] = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 -- handed to the caller, raised there
            outcome["error"] = exc

    worker = threading.Thread(target=run, name="mnemiq-window-count", daemon=True)
    worker.start()
    worker.join(DEADLINE_S if deadline is None else max(deadline, 0.0))
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("result")


def check_window(con, snapshot, settings, dialect: str, grants: GrantSet | None = None,
                 http: httpx.Client | None = None, who: str = "") -> WindowReport:
    prompts = largest_prompts(con, snapshot, settings, dialect, grants or everything(snapshot))
    return _count(prompts, settings, http, who)


def grant_sets(authz, settings, allowed=None) -> list[tuple[str, GrantSet]]:
    """(label, grants) for each distinct view to measure: every role the policy declares, and the
    configured identity, whose roles merge into one grant that may be wider than any of them. Views that see no
    table are dropped, and identical grants are measured once. Other principals holding several
    roles are not: their combinations are not listed anywhere to measure.

    `allowed` says who may use the endpoint being measured. Counting a prompt sends it there, so a view no caller of this
    endpoint could send is left out: the sending is the disclosure, whatever the server answers."""
    from mnemiq.config import identity_from_settings
    from mnemiq.contract import IdentityContext

    roles = getattr(authz, "policy_roles", None)
    identities = [(f"role {role}", IdentityContext(tenant_id="boot", principal_id="boot", roles=[role]))
                  for role in (roles() if roles is not None else [])]
    identity = identity_from_settings(settings)
    identities.append((f"identity {identity.principal_id}", identity))
    views = [(label, authz.grants_for(who)) for label, who in identities if allowed is None or allowed(who)]
    measured: list[tuple[str, GrantSet]] = []
    seen: set[str] = set()
    for label, grants in views:
        if grants.objects and grants.fingerprint not in seen:
            seen.add(grants.fingerprint)
            measured.append((label, grants))
    return measured


def worst_window(con, snapshot, settings, dialect: str, authz,
                 http: httpx.Client | None = None, allowed=None) -> WindowReport | None:
    """The report for the view whose largest prompt is longest, measured locally and then counted
    on the server; None when no view sees a table."""
    views = dict(grant_sets(authz, settings, allowed))
    candidates = [(label, largest_prompts(con, snapshot, settings, dialect, grants))
                  for label, grants in views.items()]
    if not candidates:
        return None
    label, prompts = max(candidates, key=lambda c: (byte_bound(c[1][0], c[1][1]), c[0]))
    report = _count(prompts, settings, http, label)
    if report.fits is False:
        # Past the window with every description: what the fit can bring it down to. Over every
        # view, not only the one heaviest with descriptions -- a view whose columns are many and
        # their descriptions short can be the heaviest without them.
        bare = [(lbl, largest_prompts(con, snapshot, settings, dialect, grants,
                                      describe=lambda _table, _column: False))
                for lbl, grants in views.items()]
        lbl, heaviest = max(bare, key=lambda c: (byte_bound(c[1][0], c[1][1]), c[0]))
        floor = _count(heaviest, settings, http, lbl)
        report = replace(report, floor_tokens=floor.real_tokens or floor.prompt_tokens,
                         floor_who=lbl)
    return report


def _count(prompts: tuple[str, str, str, int], settings, http: httpx.Client | None,
           who: str) -> WindowReport:
    system, bound, real, cards = prompts
    reply = reasoning_budget(settings.llm_model, GENERATOR_MAX_TOKENS)
    question = question_allowance(settings)

    def count(user: str):
        return count_on_server(settings.llm_base_url, settings.llm_model, system, user, http=http,
                               api_key=settings.llm_api_key)

    # One deadline for both counts, the bound first: whatever the second does, the first is kept,
    # and a real packet that could not be counted only weakens CAN to MAY.
    started = time.monotonic()
    first = _within_deadline(count, bound)
    if first is not None:
        prompt, window = first
        second = first if real == bound else _within_deadline(
            count, real, deadline=DEADLINE_S - (time.monotonic() - started))
        return WindowReport(prompt + question, reply, window, counted_by_server=True,
                            cards=cards,
                            real_tokens=None if second is None else second[0] + question,
                            who=who, question_tokens=question)

    def estimate(user: str) -> int:
        return byte_bound(system, user) + question

    return WindowReport(estimate(bound), reply, settings.llm_context_window,
                        counted_by_server=False, cards=cards, real_tokens=estimate(real), who=who,
                        question_tokens=question)

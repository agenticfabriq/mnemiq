"""Fit a packet's cards to the model server's context window (M127).

Describing every column (M112) took a design partner's largest generation prompt to 40,293 tokens,
past the 28,672-token window a 32B gets on one 24 GB card -- so every question that reached their
wide tables was refused by the server. Fewer tables did not rescue it: one 965-column table's card,
described, nearly filled the window alone.

So the cards keep every column's name and type -- a column the model cannot see, it cannot select
-- and spend descriptions where the question is: first the columns the question, a definition or a
measure names (the question also by a column's business name), then the join keys, then the
columns whose name, description and business names share the question's words. As many as the
window has room for, after the reply budget and an allowance for the corrector's feedback.

**With a server count, nothing that fits is changed.** The packet comes back as the same object,
cards byte for byte as retrieval rendered them: without a request when the prompt's UTF-8 bytes
already fit (`mnemiq.llm.window.byte_bound`: at most a token a byte, plus room for the chat
template), and on the server's count otherwise (vLLM's /tokenize, or llama.cpp's server: see
`count_on_server`) -- one round trip for each question whose
bytes do not fit, and one a minute however small the prompt, to keep the server's window current
(milliseconds on vLLM). **Without a count** (a server that cannot count, such as Ollama, and a
declared MNEMIQ_LLM_CONTEXT_WINDOW) the byte bound decides alone, and it errs long, about 2.5
times for English: such a deployment trims descriptions it has room for. That is the trade --
never too little, often too much -- and the boot check, which uses the same bound, says so.

Both doors call `fit`: `Runtime.ask` and eval's `build_engine`, after the packet is complete and
before the agent sees it, so the generator, the corrector and the judge read the same cards.
"""

from __future__ import annotations

import logging
import math
import re
import time
import unicodedata
from itertools import zip_longest
from dataclasses import dataclass, field, replace

# Defined with the boot advisory, so the boot line and the question path agree on what fits.
from mnemiq.config import DEFAULT_MAX_QUESTION_CHARS
from mnemiq.llm.window import FEEDBACK_ALLOWANCE, byte_bound
from mnemiq.semantic.cards import business_names
from mnemiq.semantic.retrieval import (
    ContextPacket,
    RetrievedCard,
    _attach_facts,
    known_relationships,
)

logger = logging.getLogger(__name__)

# A server that gave no count is asked again after this long, not on every question: long for one
# that never counted (no /tokenize, most likely), short for one that has (a passing failure).
NO_COUNT_RETRY_S = 600.0
TRANSIENT_RETRY_S = 30.0
# The server's window is re-learned after this long: a server restarted with a smaller window must
# not keep receiving prompts sized for the old one. One /tokenize a minute, at most.
WINDOW_TTL_S = 60.0
# How many times the chosen prompt is re-counted and shrunk before it is sent as it stands.
RECOUNTS = 3
# Estimates from a server-calibrated ratio stay this far under the window: the trimmed text is not
# the text that was counted.
MARGIN = 1.03
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("""a an and are as at be by for from in into is it its of on or per show the
this that to was were what which who with all any each list me our your how many much no""".split())


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


# The letters a word written in Latin letters holds beside ASCII's: those of Latin-1 Supplement (less × and ÷), Latin
# Extended-A and -B and Latin Extended Additional, and the combining marks an accent is written with when it follows its
# letter. `_LATIN_WORD` adds ASCII letters, digits and the underscore.
_LATIN_ACCENTED = r"\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u0300-\u036f\u1e00-\u1eff"
_LATIN_WORD = rf"a-z0-9_{_LATIN_ACCENTED}"
# A run of ASCII letters and digits that is a whole word: no accented Latin letter touches it, so `résumé` holds none.
_ASCII_RUN = re.compile(rf"(?<![a-z0-9{_LATIN_ACCENTED}])[a-z0-9]+(?![a-z0-9{_LATIN_ACCENTED}])")


def _composed(text: str) -> str:
    """`text` in its composed normal form (NFC): a Korean syllable written as its jamo, or an accented letter as its
    letter and its accent, reads as the one character, so a name and a question match whichever form each was typed
    in."""
    return unicodedata.normalize("NFC", text)


def _folded(text: str) -> str:
    """`text` as a name and a question are matched: case-folded and composed (`_composed`)."""
    return _composed(unicodedata.normalize("NFD", text).casefold())


def _letters(text: str) -> int:
    """How many letters `text` holds composed: characters of a Unicode letter category, so a decomposed syllable is
    one, and punctuation, symbols and accents alone are none."""
    return sum(1 for char in _composed(text) if unicodedata.category(char).startswith("L"))


def _ascii_words(text: str) -> set[str]:
    """The ASCII words a business name shares with the question, read alike from both: each run of ASCII letters and
    digits no accented Latin letter touches (`_ASCII_RUN`), so `KRW환산금액` gives `krw` and `Résumé` (or `résumé` in
    the question) gives nothing, of two letters or more, so `2024` and `A12` give nothing either, under `_words`'s own
    length and stop-word rules."""
    return {word for word in _ASCII_RUN.findall(text.lower())
            if len(word) > 2 and word not in _STOP and sum(char.isalpha() for char in word) >= 2}


def _holds_name(asked: str, name: str) -> bool:
    """Whether `asked`, a question as `_folded` reads it, holds a column's business name. A name of fewer than two
    letters (`_letters`, counted as written, before case-folding turns `ß` into `ss`) is held by none: one letter, or
    a mark alone, sits inside a great many questions. A name written all in ASCII is held only as a word, as a column's
    own name is: a short one sits inside many others ("ID" is in "paid", "SUM" in "résumé"), and one the fitter reads
    past in every question (`_STOP`: "No", "IS", "OR") is held by none. Its word ends at any character but a Latin one
    (`_LATIN_WORD`), so it is held beside Korean, which writes an abbreviation into a word (`고객ID는` holds `ID`). Any
    other name, one written with any character outside ASCII before it is case-folded, is held as contained text:
    Korean attaches particles to words (`청구액은` holds `청구액`), and the word pattern reads no Korean. Both are compared composed (`_folded`), syllable by syllable: decomposed, `사` would be held
    by `상`, whose jamo start with its own."""
    if _letters(name) < 2:
        return False
    folded = _folded(name)
    # Which rule, by the name as written: `Straße` is held as contained text, though it folds to ASCII `strasse`.
    if _composed(name).isascii():
        if folded in _STOP:
            return False
        return re.search(rf"(?<![{_LATIN_WORD}]){re.escape(folded)}(?![{_LATIN_WORD}])", asked) is not None
    return folded in asked


def rank_columns(packet: ContextPacket, snapshot, policy) -> list[tuple[str, str]]:
    """The packet's described columns, the ones a description helps most first.

    Named (the question, a definition or a measure spells the column, or the question holds one of
    its business names: see `_holds_name`), then join keys, then the rest **in turns across
    tables**: each table's best remaining column, table by table, then each table's next. Within a table the
    best is the one sharing most of the question's words (in its name counting twice, in its
    description, comment and business names once; a business name's word of two letters or more
    holding a character outside ASCII is shared where the question contains it, each read composed),
    ties in the snapshot's column order. Denied and
    masked columns are left out: their descriptions are never rendered. A column with no
    description and no comment is left out too: its business names are on its card line whatever
    the window, so the fitter has nothing of it to choose.

    In turns because one ranking over every column let a single wide table take the budget: on a
    design partner's shape, a 965-column table whose descriptions all mention "ingot" and "batch"
    got most of the descriptions sent, the batch table holding the definition's column came last
    with few, and the model answered that the batch table was missing (M127's follow-up).
    """
    order = {c.object_id: i for i, c in enumerate(packet.cards)}
    named_text = "\n".join(
        [packet.question]
        + [f"{d.term} {d.definition}" for d in packet.definitions]
        + [f"{m.label} {m.measure.expr}" for m in packet.metrics]
        + [f"{d.label} {d.expression()}" for d in packet.dimensions])
    # The question, as every name is, read composed (`_composed`) before anything is matched.
    question = _words(_composed(packet.question))
    asked_words = _ascii_words(_composed(packet.question))
    asked = _folded(packet.question)
    joins: set[tuple[str, str]] = set()
    for rel in snapshot.relationships:
        for key in rel.join_keys:
            joins.add((rel.from_, key.left))
            joins.add((rel.to, key.right))
    ranked = []
    for index, column in enumerate(snapshot.columns):
        table = column.object_id
        if table not in order or not (column.description or column.comment):
            continue
        key = (table, column.name)
        if key in policy.denied or key in policy.masked:
            continue
        names = [_composed(name) for name in business_names(column)]
        named = (re.search(rf"(?<![A-Za-z0-9_]){re.escape(column.name)}(?![A-Za-z0-9_])",
                           named_text, re.IGNORECASE) is not None
                 or any(_holds_name(asked, name) for name in names))
        tier = 0 if named else 1 if key in joins else 2
        # A word of a business name holding a character outside ASCII (Korean, say) is shared where the question
        # contains it, particles attached (`보험금은` holds `보험금`): the word pattern reads none of its Korean. Its ASCII
        # letters are read as every name's are (`_ascii_words`: `KRW환산금액` shares `krw`). One letter is no evidence:
        # it sits inside a great many words.
        held = {_folded(word) for name in names for word in name.split()
                if not word.isascii() and _letters(word) >= 2 and _folded(word) in asked}
        # Every text is read composed, as the question is.
        # A business name's ASCII words are compared with the question's read the same way (`_ascii_words`).
        shared = ((question & _words(_composed(f"{column.description or ''} {column.comment or ''}")))
                  | (asked_words & _ascii_words(" ".join(names))))
        score = 2 * len(question & _words(_composed(column.name.replace("_", " ")))) + len(shared) + len(held)
        ranked.append((tier, -score, order[table], index, key))
    ranked.sort()
    first = [entry[-1] for entry in ranked if entry[0] < 2]
    by_table: dict[str, list[tuple[str, str]]] = {}
    for entry in ranked:  # already in score order within each table
        if entry[0] == 2:
            by_table.setdefault(entry[-1][0], []).append(entry[-1])
    turns = [by_table[t] for t in sorted(by_table, key=order.__getitem__)]
    shared = [column for round_ in zip_longest(*turns) for column in round_ if column is not None]
    return first + shared


@dataclass(frozen=True)
class PromptFit:
    """Whether the prompt `fit` sends fits the model's window: its tokens, counted by the server where it counts them
    (`counted_by` "server"), else the byte bound (`"estimate"`, never an undercount), against the window less the reply
    budget (`reserve`). `budget` and `fits` are None where no window is known."""

    tokens: int
    budget: int | None
    reserve: int
    counted_by: str
    fits: bool | None


def ranked_meanings(ranked: list[tuple[str, str]], snapshot) -> list[tuple[str, str, str]]:
    """What the fitter keeps, best first: every ranked column's comment, then every ranked column's description, each
    in `rank_columns` order. Trimming from the end drops the model's descriptions before any comment, which a person
    wrote; a snapshot with no comments ranks its descriptions exactly as before."""
    by_key = {(c.object_id, c.name): c for c in snapshot.columns}
    return ([("comment", t, c) for t, c in ranked if by_key[(t, c)].comment]
            + [("description", t, c) for t, c in ranked if by_key[(t, c)].description])


@dataclass
class PromptFitter:
    """What `fit` needs to know about the model and the prompt it will be sent.

    `window` is the declared one (MNEMIQ_LLM_CONTEXT_WINDOW), the fallback: the window the server
    reports outranks it, refreshed by every count and re-learned once WINDOW_TTL_S has passed.
    `count` is `(system, user) -> (tokens, window) | None`, the server's own count, None where it
    has none.
    """

    dialect: str
    card_style: str
    reply_tokens: int
    assertive: bool = False
    declare_assumed_terms: bool = False
    reasoning: str = "none"
    rules: str = "full"
    window: int | None = None
    count: object = None
    # Both doors decline a longer question before retrieval (M147). The fitter skips one too, for a caller that fits
    # without asking first: counting it would send it whole to the server and warn about a prompt nobody will send.
    max_question_chars: int = DEFAULT_MAX_QUESTION_CHARS
    # The writer's `prompt_layout`: every count renders the user message the writer sends (M530). Last, so a caller
    # building the fitter positionally sets the fields before it where it always did.
    layout: str = "question_first"
    _server_window: int | None = field(default=None, init=False, repr=False)
    _no_count_until: float | None = field(default=None, init=False, repr=False)
    _window_seen_at: float = field(default=0.0, init=False, repr=False)
    _failures: int = field(default=0, init=False, repr=False)

    def system(self) -> str:
        """The longest system prompt a call can carry: deep mode's strategies differ in length."""
        from mnemiq.agent.loop import STRATEGIES
        from mnemiq.generate.prompts import system_prompt

        return max((system_prompt(dialect=self.dialect, strategy=s, assertive=self.assertive,
                                  declare_assumed_terms=self.declare_assumed_terms, reasoning=self.reasoning,
                                  rules=self.rules)
                    for s in (None, *STRATEGIES)), key=len)

    def fit(self, packet: ContextPacket, snapshot, grants, card_style: str | None = None) -> ContextPacket:
        """`packet` itself when it fits (or nothing says how big the window is); otherwise a copy
        whose cards carry as many descriptions as fit. Never raises: a question is not stopped by
        the step that exists to let it through. `card_style` is the form `packet` was retrieved
        in, where the mode's differs from the deployment's."""
        if len(packet.question) > self.max_question_chars:
            return packet  # declined, by the door or the agent (M147): nothing to fit, nothing to count
        try:
            return self._fit(packet, snapshot, grants, card_style or self.card_style)
        except Exception:  # noqa: BLE001
            logger.warning("prompt window: fitting the cards failed; sending them as retrieved",
                           exc_info=True)
            return packet

    def measure(self, packet: ContextPacket, snapshot, grants, card_style: str | None = None) -> PromptFit:
        """What `fit` would send for `packet`, counted as `fit` counts it, and whether it fits the window: the table-search
        check's reading of a question, which `fit` itself never refuses (it sends what it cannot trim)."""
        from mnemiq.generate.prompts import writer_user_prompt

        fitted = self.fit(packet, snapshot, grants, card_style)
        system = self.system()
        reserve = self.reply_tokens + FEEDBACK_ALLOWANCE
        user = writer_user_prompt(fitted, self.layout)
        counted = self._counted(system, user)
        tokens = counted if counted is not None else byte_bound(system, user)
        window = self._server_window or self.window
        budget = window - reserve if window else None
        return PromptFit(tokens=tokens, budget=budget, reserve=reserve,
                         counted_by="server" if counted is not None else "estimate",
                         fits=tokens <= budget if budget is not None else None)

    def _counted(self, system: str, user: str) -> int | None:
        """The server's count of this prompt, or None. A server that gave none is not asked again for
        a while -- TRANSIENT_RETRY_S if it has counted before and has failed fewer than three times in
        a row, NO_COUNT_RETRY_S otherwise (no /tokenize, most likely) -- since every question would
        otherwise pay a round trip, up to the count's deadline, for nothing. A failure also retires
        an expired server window in favour of the declared one; a success refreshes it."""
        if not callable(self.count) or (
                self._no_count_until is not None and time.monotonic() < self._no_count_until):
            return None
        counted = self.count(system, user)
        if counted is None:
            now = time.monotonic()
            self._failures += 1
            passing = self._window_seen_at and self._failures < 3
            self._no_count_until = now + (TRANSIENT_RETRY_S if passing else NO_COUNT_RETRY_S)
            if (self._server_window is not None and self.window is not None
                    and now - self._window_seen_at > WINDOW_TTL_S):
                # An expired window the server would not confirm yields to the declared one -- a
                # server restarted smaller must not keep its old limit through a failed count. With
                # no declared window, the last one the server gave is still the best word there is.
                self._server_window = None
            return None
        self._no_count_until, self._failures = None, 0
        tokens, reported = counted
        # Every count refreshes it: the latest word on the window is the server's latest answer.
        self._server_window, self._window_seen_at = reported, time.monotonic()
        return tokens

    def _fit(self, packet: ContextPacket, snapshot, grants, style: str) -> ContextPacket:
        from mnemiq.generate.prompts import writer_user_prompt

        if snapshot is None or not packet.cards:
            return packet
        system = self.system()
        reserve = self.reply_tokens + FEEDBACK_ALLOWANCE
        user = writer_user_prompt(packet, self.layout)
        ceiling = byte_bound(system, user)
        tokens = None
        if (self._server_window is None
                or time.monotonic() - self._window_seen_at > WINDOW_TTL_S):
            # The server's window outranks a declared one (MNEMIQ_LLM_CONTEXT_WINDOW is the fallback
            # for a server that reports none), so it is learned before anything is waved through:
            # a count on the first question, and again once WINDOW_TTL_S has passed.
            tokens = self._counted(system, user)
        window = self._server_window or self.window
        if window is None:
            return packet  # nothing to fit against: as before M127
        # At most a token a byte: when the bytes fit, the prompt fits, and no request leaves the
        # process.
        if tokens is None and ceiling + reserve <= window:
            return packet
        if tokens is None:
            tokens = self._counted(system, user)
            window = self._server_window or self.window  # that count may have moved it
        if (tokens if tokens is not None else ceiling) + reserve <= window:
            return packet
        if style == "bare":
            logger.warning("prompt window: the prompt needs about %d tokens against %d after the reply "
                           "budget, with no column descriptions to withhold; the server may refuse it",
                           tokens if tokens is not None else ceiling, window - reserve)
            return packet
        return self._trim(packet, snapshot, grants, system, reserve, tokens, style)

    def _trim(self, packet, snapshot, grants, system, reserve, full_tokens, style) -> ContextPacket:
        """The most descriptions, in rank order, whose prompt fits the window less `reserve`.

        Estimated from the server's counts at both ends -- the full prompt and the one with no
        descriptions -- because one average ratio is wrong for the middle: descriptions are prose
        and column names are not (measured on the partner shape: 3.96 characters a token with
        every description, 3.16 with none), so a ratio taken from the full prompt undercounts a
        trimmed one by a quarter, which the server then refused. Only a prompt the server has
        counted inside the budget is returned: the chosen one is counted and shrunk while it is
        still over, and if no count confirms it, the prompt with no descriptions -- counted at the
        start -- goes instead. Without counts, the byte bound is used throughout: it trims more
        than needed, never too little."""
        from mnemiq.generate.prompts import writer_user_prompt
        from mnemiq.semantic.cards import build_cards
        from mnemiq.sql.policy import build_access_policy

        policy = build_access_policy(snapshot, grants)
        ranked = ranked_meanings(rank_columns(packet, snapshot, policy), snapshot)
        described = sum(kind == "description" for kind, _, _ in ranked)

        def render(n: int) -> ContextPacket:
            keep = set(ranked[:n])
            texts = {c.object_id: c.text for c in build_cards(
                snapshot, policy=policy, style=style, dialect=self.dialect,
                describe=lambda table, column: ("description", table, column) in keep,
                comment=lambda table, column: ("comment", table, column) in keep)}
            fresh = [RetrievedCard(object_id=c.object_id, card=texts[c.object_id], score=c.score)
                     for c in packet.cards if c.object_id in texts]
            _attach_facts(fresh, snapshot.table_facts, style, grants=grants,
                          columns=snapshot.columns,
                          relationships=known_relationships(snapshot))
            by_id = {c.object_id: c for c in fresh}
            # A card retrieval served from the stored text (no snapshot binding) is kept as served.
            cards = [by_id.get(c.object_id, c) for c in packet.cards]
            return replace(packet, cards=cards,
                           descriptions=(sum(kind == "description" for kind, _, _ in ranked[:n]), described))

        def chars(candidate: ContextPacket) -> int:
            return len(system) + len(writer_user_prompt(candidate, self.layout))

        def budget() -> int:
            # Re-read at every decision: each count can report a new window (a server restarted
            # mid-fit), and a candidate is verified against the latest, not the one it began with.
            return (self._server_window or self.window) - reserve

        floor = render(0)
        floor_tokens = self._counted(system, writer_user_prompt(floor, self.layout)) if full_tokens is not None else None
        if floor_tokens is None:
            def estimate(candidate: ContextPacket) -> int:
                return byte_bound(system, writer_user_prompt(candidate, self.layout))
        else:
            spread = max(chars(render(len(ranked))) - chars(floor), 1)
            per_char = max(full_tokens - floor_tokens, 0) / spread

            def estimate(candidate: ContextPacket) -> int:
                return floor_tokens + math.ceil((chars(candidate) - chars(floor)) * per_char * MARGIN)

        if estimate(floor) > budget():
            logger.warning("prompt window: even with no column descriptions the prompt needs about "
                           "%d tokens against %d after the reply budget; the server may refuse it",
                           estimate(floor), budget())
            return floor
        low, high, best = 0, len(ranked), floor
        while low < high:  # the most descriptions that fit, in rank order
            mid = (low + high + 1) // 2
            candidate = render(mid)
            if estimate(candidate) <= budget():
                low, best = mid, candidate
            else:
                high = mid - 1
        if floor_tokens is not None and low:
            # The server has the last word: return a prompt it counted inside the budget, or the
            # floor, which it already did. An estimate is not enough -- descriptions differ in
            # length and density, and a shrink by their average can miss three times running.
            per_description = max((full_tokens - floor_tokens) / len(ranked), 1.0)
            verified = False
            for _ in range(RECOUNTS):
                counted = self._counted(system, writer_user_prompt(best, self.layout))
                if counted is None:
                    break
                if counted <= budget():
                    verified = True
                    break
                low = max(0, low - math.ceil((counted - budget()) / per_description) - 1)
                best = render(low)
                if low == 0:
                    break
            if not verified:
                low, best = 0, floor
                if floor_tokens > budget():  # the window shrank below even the floor mid-fit
                    logger.warning("prompt window: even with no column descriptions the prompt "
                                   "needs %d tokens against %d after the reply budget; the "
                                   "server may refuse it", floor_tokens, budget())
        logger.info("prompt window: %d of %d column descriptions and comments sent, to fit %d tokens",
                    low, len(ranked), budget())
        return best


def fitter_for(settings, dialect: str) -> PromptFitter:
    """The fitter both doors use, from the same settings the generator is built from."""
    from mnemiq.generate.generator import GENERATOR_MAX_TOKENS
    from mnemiq.generate.prompts import writer_style
    from mnemiq.llm.client import reasoning_budget
    from mnemiq.llm.window import _within_deadline, count_on_server

    def count(system: str, user: str):
        if not settings.llm_base_url:
            return None
        try:
            return _within_deadline(count_on_server, settings.llm_base_url, settings.llm_model,
                                    system, user, api_key=settings.llm_api_key)
        except Exception:  # noqa: BLE001 -- on the question path, a failed count is no count
            logger.debug("prompt window: the server count failed", exc_info=True)
            return None

    return PromptFitter(
        dialect=dialect, card_style=settings.card_style,
        reply_tokens=reasoning_budget(settings.llm_model, GENERATOR_MAX_TOKENS),
        **writer_style(settings), window=settings.llm_context_window, count=count,
        max_question_chars=settings.max_question_chars, layout=settings.prompt_layout)

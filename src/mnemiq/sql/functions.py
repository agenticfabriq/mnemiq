"""What the source says about its own functions, and whether it could be asked.

The engine cannot tell a builtin from a same-named user-defined function by parsing. sqlglot
types `log` as a builtin before the source binds it, so a UDF called `log` is invisible, and two
separate controls settled for less because of it: `lineage` marked ANY call unconfirmable (issue
#5, which made the marker fire on `count(*)` and so on nearly every real query), and
`check_unmodelled_calls` allowed any name sqlglot models, so a UDF called `median` passed and
returned an SSN from an ungranted table (M43's residual).

Both want the same fact from the same place: which names on THIS source are not builtins. They
then ask it differently, and the difference is not an inconsistency. Lineage REPORTS, so the
cheapest sound rule is right for it: any user function at all means no call is confirmable.
The decider REFUSES, so the same rule would end the product on a source with one macro -- it
splits the question instead, into the names a statement is written to ask for
(`called_names`) and the names a binder can substitute without being asked
(`may_shadow_a_builtin`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType

from mnemiq.sql.identifiers import oracle_lower, resolve, resolve_exactly
from mnemiq.sql.marks import parse_one

logger = logging.getLogger(__name__)


class CalledFunctions(tuple):
    """An adapter's `resolve_called_functions` answer: `(defined, unresolvable)`, unpacked as that pair, with the
    defined names whose call runs Oracle's own code that mnemiq does not allow as `oracle_code`
    (`FunctionInventory.oracle_code`)."""

    oracle_code: frozenset[str]

    def __new__(cls, defined, unresolvable, oracle_code=()):
        answer = super().__new__(cls, (defined, unresolvable))
        answer.oracle_code = frozenset(oracle_code)
        return answer


@dataclass(frozen=True)
class FunctionInventory:
    """User-defined function names on a source, plus whether the source could be ASKED.

    An empty answer asserts "this source defines no functions of its own". A failed lookup
    produces the same empty result and means "we do not know what it defines", and no control
    may read the second as the first. That is another instance of the absence-and-failure
    collapse this codebase keeps finding (see `ViewInventory` and `authz/grants.py`'s
    EMPTY/UNAVAILABLE for the same shape). No ordinal is written here: this codebase keeps
    finding new ones and a typed count is one more thing to go stale.

    `available` is whether the source answered. `asked` is whether anyone put the question,
    which `available` cannot carry: an adapter with no inventory method and one whose query
    failed both produce nothing, and they deserve different responses. Declining to CERTIFY
    lineage costs nothing in either case; refusing every function because a fixture never asked
    would be harsh.

    Deliberately NOT a `frozenset` subclass, unlike `ViewInventory`'s `dict`. That inheritance
    buys back-compat for callers holding a bare mapping, and this type has no such callers to
    keep. It costs the thing the type exists for: measured on the subclassing version,
    `FunctionInventory(()) == FunctionInventory.unavailable()` was True with equal hashes, so a
    memo keyed on one returned the other, and `unavailable | other` produced a plain frozenset
    whose missing flags read as available under the codebase's `getattr(x, "available", True)`
    idiom. A federated caller unioning per-source inventories would have certified lineage over
    a source whose lookup failed, and the only sign would be a reason absent from an audit
    record. Names are reached through `defines()`, which is what both callers actually want.
    """

    names: frozenset[str] = field(default_factory=frozenset)
    available: bool = True
    asked: bool = True
    reason: str = ""   # declared for every constructor, not only the failing one
    # Asked and not answered because the SOURCE did not answer, by the adapter's own reading of
    # its driver's fault (`source_did_not_answer`, the proof seam's question): an outage, which
    # no rewrite of the statement mends. False for a fault the adapter does not know, which keeps
    # the retry M98 gives a catalogue call that raised (M180).
    unanswered: bool = False
    # What the source was asked and could not answer, in the words a refusal puts after "could not say": its functions
    # (`FUNCTIONS_ASKED`), the code it runs that no call names (`UNNAMED_ASKED`), or on PostgreSQL its builtins
    # (`BUILTINS_ASKED`) or what an unqualified call reaches (`REACHABLE_ASKED`), so the refusal names the read that
    # failed. Read only where `available` is False.
    unanswered_question: str = "which functions it defines"
    # Whether this answer also covers what a VIEW BODY on this source may invoke. It does not,
    # for a Postgres attachment: measured, `SELECT median(1)` binds to DuckDB's aggregate and a
    # Postgres UDF is unreachable from a generated query, but reading a Postgres view whose body
    # calls that same UDF returns its value -- it ran server-side, where DuckDB's binder never
    # looked. So `duckdb_functions()` answers the top-level question completely and the
    # view-body question not at all, and a consumer walking view bodies must know which it has.
    # Without this field the Postgres path returns an empty list that reads as `certain`, which
    # would certify a server-side UDF as a builtin. Prose in a docstring cannot carry that.
    #
    # Defaults FALSE. The first version defaulted True, so the obvious wiring --
    # `FunctionInventory.of(adapter.user_functions())` -- produced exactly the certification the
    # field was added to prevent, and the guard failed open on arrival. A producer that knows
    # its catalogue covers view bodies says so; forgetting yields the conservative answer, which
    # is the inversion `writes_enabled` took in M3 and `unrecognised_source` took for shapes.
    covers_view_bodies: bool = False
    # What the source calls a BUILTIN, or None for "never asked". Only used to answer one
    # question -- whether any name in `names` shadows one -- and that question is what makes a
    # call's true binding underivable from the text. Measured: with a macro named `count_star`
    # in an attached read-only DuckDB file, `SELECT count(*) FROM claim` returned an SSN from an
    # ungranted table. `count_star` appears in no spelling of that query, in no dialect, because
    # it is the BINDER's name for `COUNT(*)`. A macro can only be reached that way if its name
    # is a builtin, so the intersection is exactly the set of sources where names cannot be
    # trusted at all.
    #
    # `None`, not an empty frozenset, for the reason the type exists: an empty answer would
    # assert "this source shadows nothing", which is the absence-and-failure collapse in the
    # one place it would fail open. Defaulting to None makes forgetting conservative.
    builtins: frozenset[str] | None = None
    # Whether anyone PUT the builtin question, which `builtins is None` cannot carry: an
    # adapter with no `builtin_functions` and one whose call raised both leave it None. The
    # same split as `available` and `asked` above, one level down, and it exists for the same
    # reason -- the refusal names a different owner for each, and telling an adapter author to
    # implement a method they already implemented sends them to fix working code.
    builtins_asked: bool = False
    # The subset of `names` a query can call WITHOUT qualifying it, or None for "not known".
    # Only `may_shadow_a_builtin` reads it, and only because that rule is the coarse one: a
    # binder rename can only reach a function the query could have called unqualified, so a
    # macro in a schema off the search path cannot collect `COUNT(*)`. `names` stays whole,
    # because a query may still qualify and the bare name read off the rendered text catches it.
    #
    # None falls back to `names`, which is what an adapter that cannot scope its catalogue gets
    # -- the same shape as `builtins`, and conservative in the same direction.
    reachable: frozenset[str] | None = None
    # Whether this SOURCE'S BINDER resolves a builtin before a schema object of the same name.
    # Measured per engine, because the two live engines disagree and the disagreement decides
    # whether the coarse rule is needed at all:
    #
    #   DuckDB  -- `count(*)` binds a macro named `count_star`, and `SELECT length('abc')` binds
    #             a macro named `length`. The builtin loses, so a name the query never says can
    #             collect the call, and only the coarse rule can catch that.
    #   Oracle  -- with a `LENGTH` function owned by the caller, `SELECT length('abc')` returns
    #             3, the builtin. The UDF answers only to `appuser.length(...)`. No FUNCTION
    #             name the query omits can reach it, so there is nothing for the coarse rule to
    #             catch and refusing the whole source would be pure cost.
    #
    # Read narrowly: this is about names a BINDER substitutes, not about every way user code
    # runs. An Oracle virtual column executes a UDF that the statement never names at all, which
    # no setting of this flag affects and this guard does not see (M100).
    #
    # Defaults FALSE: an engine nobody measured is assumed to behave like DuckDB, which is the
    # conservative half. Forgetting yields a refusal, not a leak.
    binder_prefers_builtins: bool = False
    # Names that must REFUSE A CALL without being evidence this source defines functions.
    # The third category, and `names` was doing both jobs: `calls_are_confirmable` is
    # `licensed and not names`, so ANY name downgrades the whole source's completeness.
    #
    # M104, measured: an Oracle schema defining nothing of its own, plus one
    # `PUBLIC orders FOR orders@ERP_LINK` over a remote TABLE, put `orders` in `names` and
    # flipped `calls_are_confirmable` from True to False -- `completeness='unknown'` on every
    # answer carrying any call. A link to a table is the common enterprise shape and nothing
    # local can tell it from a link to a function, so the alias must still refuse a call; what
    # it must not do is assert the source has functions, which is a different claim.
    #
    # Not read by `may_shadow_a_builtin`: an unresolvable alias cannot be reached by a binder
    # rename, because the binder would have to resolve it to do that, and the one engine that
    # produces these sets `binder_prefers_builtins` anyway.
    unresolvable: frozenset[str] = field(default_factory=frozenset)
    # The names this answer is FOR, or None for a whole-source answer. M101: reading a whole
    # Oracle dictionary cost 4.8 s a decision at 107,886 synonyms, so an adapter whose binder
    # prefers builtins is asked only about the names a statement calls (`inventory_from(adapter,
    # called=...)`), and `names` and `unresolvable` then speak for those alone -- empty means none
    # of THEM is defined, not that the source defines nothing. Every reader goes through
    # `answers_for` first, and a name outside this set is unknown, which refuses.
    asked_names: frozenset[str] | None = None
    # Whether a narrow answer (`asked_names`) also answers for the QUALIFIED calls it was asked about (`qualified_call`:
    # `OTHER.UPPER(x)`, `PKG.MEMBER(x)`), placing each one in neither `names` nor `unresolvable` at no code of a
    # user's. Measured on Oracle Free 23: a qualified call runs what its qualifier names, another schema's function
    # named like a builtin included, so a qualified call is decided only where the source placed it. Defaults FALSE:
    # an adapter that never said it answers for qualified calls places none, and each such call refuses.
    places_qualified: bool = False
    # The names in `names` whose call runs Oracle's own code that mnemiq does not allow (`ORACLE_ALLOWED` in
    # `mnemiq.adapters.oracle`): a member of an Oracle package or type the list leaves out, or a function of an Oracle
    # schema. Every control reads them in `names`; only the refusal's sentence reads this, which a source's own
    # function would make false.
    oracle_code: frozenset[str] = field(default_factory=frozenset)
    # The source's own code a statement runs without naming it, each as the source describes it: on PostgreSQL an
    # operator on the search path, a cast, a domain's check, a type or an operator family, that this engine does not
    # trust (`unnamed_user_code` in `mnemiq.adapters.pg_functions`). PostgreSQL runs the operator a symbol resolves to,
    # the cast a value's types call for, an implicit one included, a domain's check on a value cast to it, and a type's
    # and an operator family's own functions as a value is read, estimated or sorted, with no name in the statement for
    # `called_names` to read. Nor is an operator's symbol safe where no builtin shares it, as a function's name would be
    # (`may_shadow_a_builtin`): sqlglot writes `<<->>`, which `pg_catalog` does not define (measured on PostgreSQL 16),
    # so a statement can spell a user's `<<->>` that no builtin's name intersects. So any of it condemns the whole
    # source. Read right after `names`: a source that could not say is `unavailable`, naming this read
    # (`UNNAMED_ASKED`); an adapter without the method reports none, which is every adapter but PostgreSQL's.
    unnamed_code: frozenset[str] = field(default_factory=frozenset)
    # The release a PostgreSQL source runs, in words, where it is older than this engine reads (`MINIMUM_RELEASE` in
    # `mnemiq.adapters.pg_functions`): asked before anything else, and then nothing else is (`available` is False).
    # Empty for every other source.
    unsupported_release: str = ""

    def __post_init__(self) -> None:
        # Normalised HERE, not only in `of()`. A dataclass hands out its plain constructor
        # whether or not you meant to, and that one built a broken instance:
        # `FunctionInventory({"MEDIAN"}).defines("median")` was False and `hash()` raised on the
        # unfrozen set, while `of()` a few lines down did the right thing. Two constructors with
        # different semantics is the shape of a bug nobody looks for, and the case-sensitive one
        # fails in the direction that matters -- a UDF named like a builtin read as the builtin.
        names = self.names
        # A bare string is an iterable of characters, so `FunctionInventory("median")` produced
        # {a,d,e,i,m,n} and `defines("median")` was False -- failing in the direction that
        # matters, a UDF named like a builtin read as the builtin. The guard was in `of()` only,
        # which left the two constructors disagreeing about the same input.
        if isinstance(names, str):
            names = [names]
        object.__setattr__(self, "names", frozenset(fold_name(n) for n in names))
        # Same normalisation, same reasons: a bare string splayed into characters, and a
        # case-sensitive set reading a UDF as a builtin.
        unresolvable = self.unresolvable
        if isinstance(unresolvable, str):
            unresolvable = [unresolvable]
        object.__setattr__(self, "unresolvable", frozenset(fold_name(n) for n in unresolvable))
        oracle_code = self.oracle_code
        if isinstance(oracle_code, str):
            oracle_code = [oracle_code]
        # Only a name this answer defines: the sentence is never the reason a call is refused.
        object.__setattr__(self, "oracle_code", frozenset(fold_name(n) for n in oracle_code) & self.names)
        unnamed = self.unnamed_code
        if isinstance(unnamed, str):
            unnamed = [unnamed]
        object.__setattr__(self, "unnamed_code", frozenset(unnamed))  # descriptions, kept as the source wrote them
        asked = self.asked_names
        if asked is not None:
            if isinstance(asked, str):
                asked = [asked]
            object.__setattr__(self, "asked_names", frozenset(fold_name(n) for n in asked))
        reachable = self.reachable
        if reachable is not None:
            if isinstance(reachable, str):
                reachable = [reachable]
            object.__setattr__(self, "reachable", frozenset(r.lower() for r in reachable))
        builtins = self.builtins
        if builtins is not None:
            # An answer implies the question. Without this the constructor can build "the
            # catalogue answered, but nobody asked", which the field's own comment forbids and
            # which a later reader would take at face value.
            object.__setattr__(self, "builtins_asked", True)
            if isinstance(builtins, str):
                builtins = [builtins]
            object.__setattr__(self, "builtins", frozenset(b.lower() for b in builtins))

    @classmethod
    def of(cls, names, **kw) -> "FunctionInventory":
        """Build from any iterable of names, folded to lower case.

        A convenience over the constructor for the common "I have an iterable" case. Both
        normalise the NAMES identically, in `__post_init__`, so neither can be the trap that
        one of them was. They still differ on empty input: `of()` maps a falsey argument to
        `()`, so `of(None)` is an empty inventory where the constructor would raise.
        """
        # Passed straight through: freezing here would splay a bare string into characters
        # BEFORE `__post_init__` could guard it, which is how the two constructors kept
        # disagreeing after the guard moved.
        return cls(names or (), **kw)

    @classmethod
    def unavailable(cls, reason: str = "", *, unanswered: bool = False,
                    question: str = "which functions it defines") -> "FunctionInventory":
        """Asked and could not answer `question` (`unanswered_question`). Denies certification, never an answer."""
        return cls(available=False, asked=True, reason=reason, unanswered=unanswered, unanswered_question=question)

    @classmethod
    def never_asked(cls) -> "FunctionInventory":
        """Nobody put the question -- an adapter without the method, or a bare fixture."""
        return cls(available=True, asked=False)

    def defines(self, name: str) -> bool:
        """True when THIS source is known to define `name` itself -- and, for an answer asked
        about other names (`asked_names`), True for this one, since nothing rules it out."""
        return fold_name(name) in self.names or not self.answers_for([name])

    def answers_for(self, called) -> bool:
        """Whether `names` and `unresolvable` speak for every one of `called`: always, for a
        whole-source answer; for a narrow one (M101), only when it was asked about each."""
        return self.asked_names is None or {fold_name(n) for n in called} <= self.asked_names

    @property
    def certain(self) -> bool:
        """Whether a caller may treat a name absent from `names` as a builtin.

        Top-level calls only. A consumer walking view bodies wants `certain_for_view_bodies`.
        """
        return self.available and self.asked

    @property
    def certain_for_view_bodies(self) -> bool:
        """The same licence, for a call found inside a view body rather than the query."""
        return self.certain and self.covers_view_bodies

    @property
    def may_shadow_a_builtin(self) -> bool:
        """Whether some call here could bind to a user function under a name the SQL never says.

        A user function is reachable in two ways. Under its own name, which the statement must
        then spell, so enumerating the names a statement calls finds it. Or under a builtin's
        name, where the engine's binder supplies a name the statement never contains -- DuckDB
        turns `COUNT(*)` into `count_star`, and a macro called `count_star` collects the call.
        Only the second is underivable, and only a name that IS a builtin can be reached that
        way. So this is the whole question of whether names can be trusted on this source.

        Three answers rather than two. Nothing defined, nothing to shadow. Builtins never
        asked, so assume the worst -- but only for a source that defines something, which keeps
        the conservative default off every source that has no user functions at all.

        And the question is asked of the REACHABLE names, not all of them, because a binder
        rename can only ever land on a function the query could have called unqualified. A
        macro in a schema off the search path is invisible to `COUNT(*)`; counting it condemned
        whole sources that were answering correctly.
        """
        if self.binder_prefers_builtins:
            # Nothing to catch: this engine hands an unqualified call to its own builtin, so a
            # user function of that name is reachable only by a query that SPELLS the
            # qualification -- which `called_names` reads off the rendered text. Checked before
            # `builtins`, so an engine whose catalogue of builtins is unreadable still gets this
            # answer instead of a whole-source refusal it does not need.
            return False
        # The names a query could have called unqualified, which is the only way a BINDER
        # rename can land on a user function. Scoped, because the unscoped version condemned a
        # whole source over a macro in a schema nothing on the search path can reach.
        candidates = self.names if self.reachable is None else self.reachable
        if not candidates:
            return False
        if self.builtins is None:
            return True
        return bool(candidates & self.builtins)


def inventory_from(adapter, called=None) -> FunctionInventory:
    """Ask an adapter what it defines, in the one place, so two callers cannot drift.

    LIVE, not from the snapshot, which is where `inventory_for(views)` reads. The two differ
    because their staleness fails in opposite directions. A view body is policy content: the
    snapshot holds the body governance was reasoned about, and a body that drifted since is a
    governance change worth noticing. A function list is not policy, it is what names mean --
    and a UDF created since the snapshot would read as a builtin, failing open in exactly the
    direction M43 is about. Measured at ~13ms against queries that take seconds -- two scans of
    `duckdb_functions()`, one per half.

    Three answers, matching the three the type keeps apart. An adapter with no `user_functions`
    was never asked. One that raises was asked and could not answer. Anything else is an answer,
    including an empty one.

    `called` is what the statement calls (`called_names`). Given it, an adapter that can answer
    by name AND whose binder prefers builtins is asked about those names alone, plus what its
    virtual columns call (M101). Per-name is sound only there: where a binder can rename a call
    -- DuckDB's `COUNT(*)` reaching a macro named `count_star` -- no list of names a statement
    spells is the whole question, so every other adapter still answers for the whole source.
    """
    if called is not None and _answers_by_name(adapter):
        return _inventory_for_names(adapter, called)
    if adapter is None or not hasattr(adapter, "user_functions"):
        return FunctionInventory.never_asked()
    # On PostgreSQL the release first: the reads below need columns release 14 added, and a source on an earlier one
    # is declined saying so, not as one whose catalogue failed.
    if _every_read_required(adapter) and hasattr(adapter, "unsupported_release"):
        try:
            release = adapter.unsupported_release()
        except Exception as exc:
            return _unanswered(adapter, exc, question=RELEASE_ASKED)
        if release:
            return FunctionInventory(available=False, asked=True, reason="unsupported release",
                                     unanswered_question=RELEASE_ASKED, unsupported_release=release)
    try:
        names = adapter.user_functions()
        # SAME try, so one outage decides one way. Both are live dictionary reads carrying the
        # same security property, and handling them separately let a raise on this one fall
        # through to an empty set while the same raise on the other refused every statement.
        unresolvable = _unresolvable_from(adapter)
    except Exception as exc:
        # The TYPE, not the message. A source's exception text is made of the caller's schema
        # and can carry a DSN, and this reason reaches an audit record (M94).
        return _unanswered(adapter, exc)
    try:
        unnamed = _unnamed_from(adapter)
    except Exception as exc:
        # Decided as the read above is, unavailable, but saying which read failed: a source whose functions were
        # listed and whose operators could not be (Superset refusing `pg_operator` to a person) is not one that
        # could not say which functions it defines.
        return _unanswered(adapter, exc, question=UNNAMED_ASKED)
    # On PostgreSQL every read is required: a source that could not list its builtins, or what an unqualified call
    # reaches, is decided as one that could not list its functions, naming the read (`_every_read_required`).
    required = _every_read_required(adapter)
    try:
        builtins, builtins_asked = _builtins_from(adapter, required=required)
    except Exception as exc:
        return _unanswered(adapter, exc, question=BUILTINS_ASKED)
    try:
        reachable = _reachable_from(adapter, required=required)
    except Exception as exc:
        return _unanswered(adapter, exc, question=REACHABLE_ASKED)
    return FunctionInventory.of(
        names,
        covers_view_bodies=getattr(adapter, "functions_cover_view_bodies", False),
        builtins=builtins,
        builtins_asked=builtins_asked,
        reachable=reachable,
        binder_prefers_builtins=getattr(adapter, "binder_prefers_builtins", False),
        unresolvable=unresolvable,
        unnamed_code=unnamed,
    )


# What a source is asked, in the words a refusal puts after "could not say" (`FunctionInventory.unanswered_question`).
FUNCTIONS_ASKED = "which functions it defines"
UNNAMED_ASKED = ("which of its operators, casts, domain checks, types and operator families run code this engine "
                 "does not trust")
BUILTINS_ASKED = "which names are its builtins"
RELEASE_ASKED = "which PostgreSQL release it runs"
REACHABLE_ASKED = "which of its functions a call naming no schema reaches"


def _every_read_required(adapter) -> bool:
    """Whether a failure of any of the function inventory's reads makes the source's answer unavailable: on PostgreSQL,
    the direct adapter's and Superset mode's alike, where the builtins and what an unqualified call reaches are read by
    the same statements as the functions, and a read that failed says the source could not be read as it was asked.
    Elsewhere the two are optional (`_builtins_from`, `_reachable_from`), as they always were."""
    dialect = getattr(adapter, "dialect", None)
    return isinstance(dialect, str) and dialect.lower() in ("postgres", "postgresql")


def _unanswered(adapter, exc: Exception, question: str = FUNCTIONS_ASKED) -> FunctionInventory:
    """The inventory a catalogue call that raised gives: unavailable, and unanswered where the
    adapter reads the fault as the source not answering (M180). A source down before the decider
    starts fails here first, and read as a fault worth retrying it cost three model calls (eight
    on the deep path) and reached the caller as an ungovernable source, where the proof seam
    reports the same outage after one."""
    from mnemiq.sql.prove import source_did_not_answer

    down = source_did_not_answer(adapter, exc)
    if down:
        # The operator's record, as at the proof: the reason kept on the inventory is the type.
        logger.warning("The source could not be asked %s: %s", question, exc)
    return FunctionInventory.unavailable(type(exc).__name__, unanswered=down, question=question)


def _answers_by_name(adapter) -> bool:
    return (adapter is not None and hasattr(adapter, "resolve_called_functions")
            and getattr(adapter, "binder_prefers_builtins", False))


def _inventory_for_names(adapter, called) -> FunctionInventory:
    """The narrow answer (M101): defined and unresolvable among the names asked about.

    The virtual columns' calls are asked about too, because `opaque_columns` reads the same
    inventory for them, and a name it was not asked about counts as defined there -- a virtual
    column calling `upper` would otherwise be refused for want of a question. If they cannot be
    read here, `opaque_columns` reads them again and fails closed on its own.
    """
    asked = frozenset(fold_name(n) for n in called) | _virtual_column_calls(adapter)
    try:
        answer = adapter.resolve_called_functions(asked)
        defined, unresolvable = answer
    except Exception as exc:
        # The TYPE, never the message, as for `user_functions` (M94).
        return _unanswered(adapter, exc)
    builtins, builtins_asked = _builtins_from(adapter)
    return FunctionInventory.of(
        defined,
        asked_names=asked,
        covers_view_bodies=getattr(adapter, "functions_cover_view_bodies", False),
        builtins=builtins,
        builtins_asked=builtins_asked,
        binder_prefers_builtins=True,
        unresolvable=unresolvable,
        places_qualified=getattr(adapter, "resolves_qualified_calls", False),
        oracle_code=getattr(answer, "oracle_code", ()),
    )


def _virtual_column_calls(adapter) -> frozenset[str]:
    """What the source's virtual columns call, read as `opaque_columns` reads each, so a narrow answer is asked about
    them; an expression that cannot be read is opaque there and asks nothing here."""
    if not hasattr(adapter, "virtual_columns"):
        return frozenset()
    try:
        columns = adapter.virtual_columns()
    except Exception:
        return frozenset()
    found: set[str] = set()
    for _, _, expression in columns:
        try:
            found |= names_called_in(expression, _expression_dialect(adapter))
        except UnreadableCalls:
            continue
    return frozenset(found)


def _expression_dialect(adapter) -> str | None:
    """The dialect a source's stored expressions are written in: the adapter's own, where it names one."""
    return getattr(adapter, "dialect", None)


def _reachable_from(adapter, *, required: bool = False) -> frozenset[str] | None:
    """Which of the source's own functions answer to an unqualified call, or None if unasked.

    Optional like `builtin_functions`, and it costs precision rather than soundness in the same
    direction: without it every user function counts as reachable, which is where this started.
    Where `required` (`_every_read_required`), a failure RAISES, for `inventory_from` to read as
    unavailable.
    """
    if adapter is None or not hasattr(adapter, "reachable_user_functions"):
        return None
    try:
        return frozenset(n.lower() for n in adapter.reachable_user_functions())
    except Exception:
        if required:
            raise
        return None


def _unresolvable_from(adapter) -> frozenset[str]:
    """Aliases this source can neither resolve nor rule out. RAISES if the source cannot say.

    Absence and FAILURE are opposite here, and an earlier version of this collapsed them into
    an empty set with the justification that "forgetting it only means such names stay in
    `names`, where they already refuse a call". That was disproven by the same diff: the
    Oracle adapter stopped putting link aliases in `user_functions`, so an empty return leaves
    such a name in NEITHER set and the guard clears the call. Measured with a stub whose
    `unresolvable_aliases()` raised ORA-03113: `decide` APPROVED
    `SELECT add_days(1) FROM dbl_claim` -- the exact statement M102 measured returning an
    ungranted SSN, re-approved through the new door.

    So a raise PROPAGATES, and `inventory_from` turns it into `unavailable` exactly as it does
    for `user_functions`. Two live dictionary reads deciding opposite ways on one outage was
    the asymmetry that made this unsafe.

    ABSENCE still means empty, and that stays safe: an adapter without the method has no
    concept of an unresolvable alias, so whatever it knows is already in `names`.
    """
    if adapter is None or not hasattr(adapter, "unresolvable_aliases"):
        return frozenset()
    return frozenset(n.lower() for n in adapter.unresolvable_aliases())


def _unnamed_from(adapter) -> frozenset[str]:
    """The source's own code a statement runs without naming it (`FunctionInventory.unnamed_code`). RAISES where the
    source cannot say, as `_unresolvable_from` does, and `inventory_from` reads that as unavailable. Absence means
    none, the answer every adapter gave before: on DuckDB a macro an operator reaches is a name a binder substitutes,
    which `may_shadow_a_builtin` reads.

    Not asked by the narrow answer (`_inventory_for_names`), which is given only where the binder prefers a builtin,
    Oracle alone, and no Oracle adapter has the method."""
    if adapter is None or not hasattr(adapter, "unnamed_user_code"):
        return frozenset()
    return frozenset(adapter.unnamed_user_code())


def _builtins_from(adapter, *, required: bool = False) -> tuple[frozenset[str] | None, bool]:
    """The source's own builtin catalogue and whether the question was put at all. Where `required`
    (`_every_read_required`), a failure RAISES, for `inventory_from` to read as unavailable.

    Separate from `user_functions` because a consumer that never asks still gets the
    conservative answer out of `may_shadow_a_builtin` -- soundness does not depend on it. What
    depends on it is whether the source can answer anything at all: without this, a source
    holding one macro has every read and every write against it refused. Optional in the sense
    that omitting it cannot open a hole, not in the sense that omitting it is cheap -- the
    refusal is classified unrepairable, so the caller gets it at once (M98) rather than after a
    round of retries that cannot succeed -- one clean refusal naming what to change.
    """
    if adapter is None or not hasattr(adapter, "builtin_functions"):
        return None, False
    try:
        return frozenset(n.lower() for n in adapter.builtin_functions()), True
    except Exception:
        if required:
            raise
        # No reason string, unlike the `user_functions` failure -- that one changes what the
        # inventory MEANS, while this lands on the default the field already has. The fact that
        # it was ASKED is kept, though: it is the difference between an adapter that has not
        # implemented this and one whose source would not answer, and the refusal says which.
        return None, True


@dataclass(frozen=True)
class Unanswered:
    """What `opaque_columns` gives where the source did not answer (M180): an outage, apart from
    None, a fault a retry may clear, as `FunctionInventory.unanswered` is apart from `unavailable`.
    `reason` is the fault's type, never its text (M94)."""

    reason: str = ""


def opaque_columns(adapter, inventory: FunctionInventory) -> frozenset[tuple[str, str]] | None | Unanswered:
    """(table, column) pairs whose stored expression this engine cannot attribute.

    A virtual column is a route to user code with no call in the statement, which is the third
    shape of that this codebase has found -- after `count(*)` binding a macro named `count_star`
    and `SELECT id + 1` binding one named `+`. Each time the answer was to stop enumerating
    shapes and ask the source a different question; this is that question for columns.

    Opaque means the expression NAMES something this source defines. Arithmetic does not --
    `"QTY"*"PRICE"` calls nothing -- and refusing every virtual column would cost a legitimate
    modelling feature to close a route that needs a function to be a route at all.

    Three answers, not two. An adapter that cannot report virtual columns yields an empty set,
    which is the state every adapter shipped in. One that was ASKED and could not answer yields
    **None**, and the guard refuses on it.

    The first version returned an empty set for both, with a comment arguing that the permissive
    reading was safe because `check_access` still stands. That is exactly backwards:
    `check_access` sees a column the snapshot lists and passes it, which is the whole reason
    this function exists. Measured on the first version -- with `virtual_columns()` raising,
    `SELECT leaked FROM vc_t` was APPROVED, so a catalogue outage switched the control off. The
    absence-and-failure collapse, argued for in a comment.

    An inventory that is not `certain` yields every virtual column, because then no name in an
    expression can be cleared.
    """
    if adapter is None or not hasattr(adapter, "virtual_columns"):
        return frozenset()
    try:
        columns = adapter.virtual_columns()
    except Exception as exc:
        # The second seam a source already down can meet first: on Oracle a statement calling no
        # function asks the per-name inventory about no names, which never reaches the source
        # (Codex's review of M180: `SELECT id FROM claim` kept the retry).
        from mnemiq.sql.prove import source_did_not_answer

        if source_did_not_answer(adapter, exc):
            logger.warning("The source could not be asked which of its columns are computed: %s", exc)
            return Unanswered(type(exc).__name__)
        return None
    if not inventory.certain:
        return frozenset((t, c) for t, c, _ in columns)
    def opaque(expression: str) -> bool:
        try:
            called = names_called_in(expression, _expression_dialect(adapter))
        except UnreadableCalls:
            return True  # its calls cannot be read, so none can be attributed
        return bool(
        # BOTH sets. A link alias left `names` when M104 split the two categories, so a
        # virtual column whose stored expression reaches one stopped being flagged -- the
        # M100 route back, for that one shape, in the same diff that moved the name.
        #
        # MEASURED: Oracle refuses `GENERATED ALWAYS AS (link_syn(id))` with ORA-02069,
        # "global_names parameter must be set to TRUE for this operation", while the same DDL
        # over a LOCAL function is accepted -- so the refusal is about the link and no such
        # column can exist on a default instance. But that error names a SETTING, so with
        # `global_names=TRUE` it may be permitted, and the union costs nothing where it is not.
        # And a name a narrow answer was not asked about (M101), which nothing has ruled out.
            called & (inventory.names | inventory.unresolvable)
            or not inventory.answers_for(called)
            # A qualified call a narrow answer could not place (`places_qualified`) runs what its qualifier names.
            or (inventory.asked_names is not None and not inventory.places_qualified
                and any(split_qualified(name) for name in called)))

    return frozenset((table, column) for table, column, expression in columns if opaque(expression))


def calls_are_confirmable(inventory: FunctionInventory, *, in_view_body: bool,
                          called=None) -> bool:
    """Whether a call in this statement can be taken for a builtin.

    ONE question about the SOURCE, not one per call, and that is the whole design. Three earlier
    attempts tried to name each call and match it against the catalogue. Each leaked, because a
    call's bound name is not recoverable from the text or the tree:

      * as WRITTEN misses what executes -- `len(name)` reaches the source as `LENGTH(name)` and
        bound a macro named `length`
      * as RENDERED misses what the engine itself renames -- DuckDB binds `count(*)` to
        `count_star`, `EXTRACT(...)` to `date_part` and `CURRENT_DATE` to `current_date()`, none
        of which appear in sqlglot's output
      * and a VIEW BODY binds as WRITTEN, since the source stored that text, so the rendering
        argument inverts for bodies

    Each returned COMPLETE over a macro reading another table. M56, three times, from one wrong
    assumption -- which is why this stopped being patched and changed shape instead.

    The question is not "which name is this call" but "could any call here be a UDF". If the
    source defines no functions of its own, no call can be one, however it is spelled. If it
    defines any, this engine cannot say which call is which, and says so.

    Cruder than per-call matching, and sound, which the precise version was not. The cost is
    that a source defining one unrelated helper downgrades every answer. The benefit is that no
    spelling, rename or dialect quirk can make a UDF read as a builtin.

    **Except where a narrow answer was given (M101, Oracle), which asks per name -- `called`, the
    names `called_names` read off the statement as rendered.** Each of the three leaks above is
    closed there by something other than coarseness: the rendering in both dialects is what the
    source is handed, so a written spelling cannot hide an executed one; Oracle's binder prefers
    a builtin to a user function of the same name (measured), so no rename reaches one; and a
    view body is never licensed on Oracle, which does not claim `covers_view_bodies`. A link
    alias counts here as well: in a whole-source answer it was kept out because a link to a
    TABLE would downgrade every answer (M104), while a statement that CALLS one cannot be
    confirmed. A name the answer was not asked about, or no `called` at all, is unconfirmed.
    """
    licensed = inventory.certain_for_view_bodies if in_view_body else inventory.certain
    if inventory.unnamed_code:
        return False  # code no call names runs wherever the operator or the cast is reached
    if inventory.asked_names is None:
        return licensed and not inventory.names
    if called is None or not inventory.answers_for(called):
        return False
    spelled = {fold_name(n) for n in called}
    if not inventory.places_qualified and any(split_qualified(name) for name in called):
        return False
    return licensed and not (spelled & (inventory.names | inventory.unresolvable))


# One part of a name: quoted (as written, case and all) or not (folded), letters of any alphabet included.
_PART = r'(?:"[^"]+"|[^\W\d][\w$#]*)'
# A called name as `qualified_call` writes one: two parts or more.
_QUALIFIED_NAME = re.compile(rf"^{_PART}(?:\.{_PART})+$")
_PARTS = re.compile(_PART)
# A node's whole rendering when it is a bare name, or a dotted run of them, with no call syntax: `SESSION_USER`, `WEEK`.
_BARE_NAME = re.compile(rf"^\s*({_PART}(?:\s*\.\s*{_PART})*)\s*$")


def oracle_called_part(text: str, quoted: bool = False) -> str:
    """One part of a name a statement calls on Oracle, as a called name holds it: in double quotes, as written, where
    the call quotes it; else Oracle's own fold of it (`identifiers.resolve`, a letter at a time, `ß` kept), in lower
    case as Oracle's LOWER writes it (`oracle_called_bare`). Raises `UnreadableCalls` where the part holds a double
    quote, which no name on Oracle holds; where that fold of the name is not measured (`resolve_exactly`); or where its
    lower case does not fold back to it, so that the name asked of a source would be another than the one Oracle
    reads."""
    if '"' in text:
        raise UnreadableCalls("a name holding a double quote")
    if quoted:
        return f'"{text}"'
    folded = resolve_exactly(text, quoted=False, dialect="oracle")
    lowered = None if folded is None else oracle_called_bare(folded, quoted=True)
    if lowered is None or resolve(lowered, quoted=False, dialect="oracle") != folded:
        raise UnreadableCalls("a name whose fold on Oracle is not known")
    return lowered


def oracle_called_bare(text: str, quoted: bool) -> str:
    """A call's name without a qualifier, as a called name holds it and a source is asked about it: a quoted name as
    written, an unquoted one folded (`oracle_called_part`), in lower case as Oracle's LOWER writes it
    (`identifiers.oracle_lower`), which is the case a source compares it in (`lower(object_name)`). Raises
    `UnreadableCalls` where the name holds a double quote, or where that lower case is not its own lower case in
    Python, which the inventory compares names in, so that no name a source holds would match it."""
    if not quoted:
        return oracle_called_part(text)
    if '"' in text:
        raise UnreadableCalls("a name holding a double quote")
    lowered = oracle_lower(text)
    if lowered.lower() != lowered:
        raise UnreadableCalls("a name Oracle's lower case keeps a capital of")
    return lowered


def qualified_call(*parts: tuple[str, bool]) -> str:
    """A call's qualifier and name as one called name, its parts joined by dots, each `(text, quoted)` part as
    `oracle_called_part` holds it. The form `called_names` and `names_called_in` give a qualified call, and
    `split_qualified` reads back."""
    return ".".join(oracle_called_part(text, quoted) for text, quoted in parts)


def fold_name(name: str) -> str:
    """A called name as the inventory compares it: folded to lower case, but for a qualified call's quoted part, which
    names the object exactly as written (`qualified_call`)."""
    if _QUALIFIED_NAME.match(name) is None:
        return name.lower()
    return ".".join(part if part.startswith('"') else part.lower() for part in _PARTS.findall(name))


def split_qualified(text: str) -> tuple[str, ...] | None:
    """The parts of a called name `qualified_call` wrote, each as Oracle stores the name a call spelling it reaches: a
    bare part folded as Oracle folds it (`identifiers.resolve`: a letter at a time, `ß` kept), a quoted one as written.
    None for a name with no qualifier."""
    if _QUALIFIED_NAME.match(text) is None:
        return None
    return tuple(part[1:-1] if part.startswith('"') else resolve(part, quoted=False, dialect="oracle")
                 for part in _PARTS.findall(text))


class UnreadableCalls(Exception):
    """The statement's calls could not be read: it could not be rendered, or a call is qualified by something no name
    reads."""


def _parts_of(node: exp.Expression) -> list[tuple[str, bool]] | None:
    """The names a qualifier is made of, `(text, quoted)` each, or None where any part is not a name."""
    if isinstance(node, exp.Identifier):
        return [(node.this, bool(node.args.get("quoted")))]
    if isinstance(node, exp.Dot):
        left, right = _parts_of(node.this), _parts_of(node.expression)
        return None if left is None or right is None else left + right
    if isinstance(node, exp.Column) and isinstance(node.this, exp.Identifier):
        parts = [node.args.get(key) for key in ("catalog", "db", "table") if node.args.get(key) is not None]
        found = [_parts_of(part) for part in [*parts, node.this]]
        return None if any(part is None for part in found) else [item for part in found for item in part]
    return None


def qualified_call_nodes(ast: exp.Expression) -> dict[int, tuple[exp.Expression, list[tuple[str, bool]]]]:
    """`id(call)` -> (the node that writes the call with its qualifier, the qualifier's parts) for every call the tree
    writes with a qualifier: a `Dot` over a call, whatever wraps the call there (`IGNORE NULLS`), and a column whose
    name is a call (`OTHER.PERCENTILE_CONT(...) WITHIN GROUP (...)`, which sqlglot reads as a column of `OTHER`). The
    call is the outermost one the qualifier reaches. Raises `UnreadableCalls` where a call's qualifier is anything but
    names."""
    found: dict[int, tuple[exp.Expression, list[tuple[str, bool]]]] = {}
    for dot in ast.find_all(exp.Dot):
        call = dot.expression if isinstance(dot.expression, exp.Func) else dot.expression.find(exp.Func)
        if call is None:
            continue  # a dotted name, no call
        parts = _parts_of(dot.this)
        if parts is None:
            raise UnreadableCalls("a call qualified by something other than names")
        found[id(call)] = (dot, parts)
    for column in ast.find_all(exp.Column):
        if isinstance(column.this, (exp.Identifier, exp.Star)):
            continue
        call = column.this.find(exp.Func)
        qualifier = [column.args.get(key) for key in ("catalog", "db", "table") if column.args.get(key) is not None]
        parts = [part for node in qualifier for part in (_parts_of(node) or [None])]
        if call is None or not qualifier or None in parts:
            raise UnreadableCalls("a column named by an expression")
        found[id(call)] = (column, parts)  # type: ignore[arg-type]
    return found


# The reading of every dialect but Oracle's, as it has always been: each name written immediately before an open
# paren in the text. Deliberately crude: it over-collects, and over-collecting is the safe direction for the one use it
# has. `FROM customer AS c(id, name)` yields `c`, which costs nothing unless the source also defines a function called
# `c` -- in which case refusing is right anyway. An earlier attempt used a scan like this to CLEAR calls by counting
# them, where the same over-collection was a leak.
_CALLED = re.compile(r"([A-Za-z_][A-Za-z_0-9$]*)\s*\(")
# A word a statement writes, quoted or not: a name, or a keyword, since a schema can define a function named by a word
# Oracle does not reserve, and a word read that is no call can only over-collect.
_WORD = re.compile(r"^[^\W\d][\w$#]*$")
# The tokens that are literals, whose text is never a name, listed by name: a keyword whose name ends like one
# (`LINESTRING`, `FIXEDSTRING`) is a word.
_LITERALS = frozenset({TokenType.STRING, TokenType.NATIONAL_STRING, TokenType.RAW_STRING, TokenType.NATIONAL_RAW_STRING,
                       TokenType.HEREDOC_STRING, TokenType.BIT_STRING, TokenType.HEX_STRING, TokenType.BYTE_STRING,
                       TokenType.UNICODE_STRING, TokenType.NUMBER})


def _is_oracle(dialect) -> bool:
    return isinstance(dialect, str) and dialect.lower() == "oracle"


def _word(token) -> tuple[str, bool] | None:
    """`(text, quoted)` for a token that is a word, a quoted name or not; None for any other token."""
    if token.token_type is TokenType.IDENTIFIER:
        return token.text, True
    if token.token_type in _LITERALS or _WORD.match(token.text) is None:
        return None
    return token.text, False


def _calls_spelled(text: str, dialect: str) -> set[str]:
    """Every name `text` calls as `dialect`'s tokenizer reads it, the one its parser reads with: each word, or dotted
    run of words, immediately before an open parenthesis, read with its bare name and, where it is qualified, with every
    part (`qualified_call`). A literal is one token, so its text is never a name. Raises `UnreadableCalls` where the
    text does not tokenize, a call is qualified by anything but names, or named by a token no name is."""
    try:
        tokens = Dialect.get_or_raise(dialect).tokenize(text)
    except Exception as exc:
        raise UnreadableCalls("a statement its dialect cannot read") from exc
    found: set[str] = set()
    for at, token in enumerate(tokens):
        if token.token_type is not TokenType.L_PAREN or at == 0:
            continue
        last = _word(tokens[at - 1])
        if last is None:
            if tokens[at - 1].token_type is TokenType.VAR:
                raise UnreadableCalls("a call named by no name")  # `FN@LINK(x)`: a name and more
            # A keyword of several words, one token here (`PRIMARY KEY`): Oracle reads its words one by one, and the
            # last of them before the parenthesis as a call's name.
            words = tokens[at - 1].text.split()
            if tokens[at - 1].token_type not in _LITERALS and len(words) > 1 and all(map(_WORD.match, words)):
                found.add(words[-1].lower())
            continue
        parts, first = [last], at - 1
        while first >= 2 and tokens[first - 1].token_type is TokenType.DOT and (part := _word(tokens[first - 2])):
            parts.insert(0, part)
            first -= 2
        if first >= 1 and tokens[first - 1].token_type is TokenType.DOT:
            raise UnreadableCalls("a call qualified by something other than names")  # `(x).f()`
        name, quoted = parts[-1]
        found.add(oracle_called_bare(name, quoted))
        if len(parts) > 1:
            found.add(qualified_call(*parts))
    return found


def call_spellings(text: str, dialect: str | None) -> list[tuple[tuple[str, bool], ...]]:
    """Every call `text` writes, as `dialect`'s tokenizer reads it: the `(text, quoted)` parts of each word, or dotted
    run of words, immediately before an open parenthesis, as written. Read as `_calls_spelled` reads calls, skipping
    what that refuses; [] where the text does not tokenize."""
    try:
        tokens = Dialect.get_or_raise(dialect).tokenize(text)
    except Exception:  # noqa: BLE001 -- the statement's own reading refuses it
        return []
    found = []
    for at, token in enumerate(tokens):
        if token.token_type is not TokenType.L_PAREN or at == 0 or (last := _word(tokens[at - 1])) is None:
            continue
        parts, first = [last], at - 1
        while first >= 2 and tokens[first - 1].token_type is TokenType.DOT and (part := _word(tokens[first - 2])):
            parts.insert(0, part)
            first -= 2
        found.append(tuple(parts))
    return found


class UnrenderedForOracle(UnreadableCalls):
    """The statement cannot be rendered for Oracle, so it is never sent there: the decider refuses a statement it
    cannot print for its target, with that reason."""


def as_oracle_receives(ast: exp.Expression) -> tuple[str, exp.Expression]:
    """The statement as Oracle is sent it (rendered for Oracle) and that text read back by Oracle's parser: what the
    guard reads names from on an Oracle target. Raises `UnrenderedForOracle` where it does not render, and
    `UnreadableCalls` where the rendering cannot be read back."""
    try:
        text = ast.sql(dialect="oracle")
    except Exception as exc:
        raise UnrenderedForOracle("a statement that does not render for Oracle") from exc
    try:
        return text, parse_one(text, read="oracle")
    except Exception as exc:
        raise UnreadableCalls("a statement whose rendering for Oracle cannot be read back") from exc


def _oracle_calls(ast: exp.Expression) -> set[str]:
    """`called_names` on Oracle: the names the statement Oracle receives calls (`as_oracle_receives`, `_calls_spelled`),
    and the word of each function node that renders as a bare name, which Oracle resolves as a function where no
    column of the query has the name (measured on Oracle Free 23: `SESSION_USER()` is sent as `SESSION_USER`, and
    `WEEK_START(x)` as `WEEK`, and each ran the schema's own function of that name)."""
    text, _ = as_oracle_receives(ast)
    found = _calls_spelled(text, "oracle")
    for node in ast.find_all(exp.Func):
        try:
            bare = _BARE_NAME.match(node.sql(dialect="oracle"))
        except Exception as exc:
            raise UnreadableCalls("a call that does not render for Oracle") from exc
        if bare is None:
            continue
        parts = [(part[1:-1], True) if part.startswith('"') else (part, False)
                 for part in _PARTS.findall(bare.group(1))]
        name, quoted = parts[-1]
        found.add(oracle_called_bare(name, quoted))
        if len(parts) > 1:
            found.add(qualified_call(*parts))
    return found


def names_called_in(expression: str, dialect: str | None = None) -> frozenset[str]:
    """Every name a stored expression calls: a virtual column's (`DATA_DEFAULT` on Oracle, `"APPUSER"."VC_UDF"("ID")`)
    or a view's body, read in the dialect it is stored in.

    On Oracle, read as Oracle reads the stored text, the expression itself and not sqlglot's rendering of it: by
    `_calls_spelled`, each call's bare name and a qualified call with every part (`qualified_call`), three parts and
    more included, and never a literal's text. `LEN(x)`, which sqlglot renders `LENGTH(x)`, calls a schema's own `len`.
    Raises `UnreadableCalls` where the expression cannot be parsed or a call read.

    Elsewhere, as it always was read: each name before an open paren in the text, over-collected on purpose, its quotes
    stripped first, since an identifier followed by `"` followed by `(` matches nothing otherwise."""
    if not _is_oracle(dialect):
        return frozenset(m.lower() for m in _CALLED.findall(expression.replace('"', "")))
    try:
        parse_one(expression, read="oracle")
    except Exception as exc:
        raise UnreadableCalls("an expression that does not parse") from exc
    return frozenset(_calls_spelled(expression, "oracle"))


def called_names(ast: exp.Expression, *dialects: str) -> frozenset[str]:
    """Every function name the SOURCE will see when this statement runs.

    Read off the RENDERED statement, not the tree and not the model's text, because rendering is what the source is
    handed: `decide` approves an AST and `target_sql` is generated from it. The written spelling is not what executes,
    `len(name)` arrives as `LENGTH(name)`; and a node loses the word, `date_trunc(...)` parsing to
    `exp.TimestampTrunc` and rendering back to `DATE_TRUNC(...)`. A weaker question than which name a call BINDS to,
    and that is what makes it safe: a missing spelling can only over-refuse, and the binder's own renames (`COUNT(*)`
    to `count_star`) are covered by `may_shadow_a_builtin`, because a rename can only ever land on a builtin's name.

    On Oracle, from the statement as Oracle receives it (`_oracle_calls`): read back by Oracle's own tokenizer and
    parser, so a call the renderer composes inside one node is read by each name it sends (`LOWER_HEX(x)` is sent as
    `LOWER(HEX(x))`, and Oracle's parser reads that back as one node again, so the names come from its tokens), a node
    that renders as a call without being a function node (`SCOPE_RESOLUTION(x)`) is read, a literal's text never is,
    and a call carrying a qualifier (`OTHER.UPPER(x)`, `PKG.MEMBER(x)`, inside `WITHIN GROUP` or `IGNORE NULLS` too) is
    read with every part it is sent with as well as its bare name. Raises `UnreadableCalls` where that statement cannot
    be read back, or a call is qualified by anything but names.

    A statement that does not render for Oracle is never sent there, and is read as any dialect that does not render.

    Elsewhere (PostgreSQL, DuckDB), as it always was: each name before an open paren in the rendered text. That is how
    a statement is read in every dialect given where its target, the last one, is not Oracle.

    Read once per dialect given: the parse dialect and the execution target can spell the same node differently, and
    more names can only over-refuse. Raises `UnreadableCalls` when none of them renders, rather than returning an empty
    set -- a caller reading that as "no calls" would clear every one of them.
    """
    found: set[str] = set()
    rendered = False
    target = dialects[-1] if dialects else None  # `decide` gives the parse dialect, then the target
    for dialect in dict.fromkeys(dialects or (None,)):
        if _is_oracle(dialect) and _is_oracle(target):
            try:
                found |= _oracle_calls(ast)
            except UnrenderedForOracle:
                continue  # never sent to Oracle, as a dialect that does not render
            rendered = True
            continue
        try:
            text = ast.sql(dialect=dialect) if dialect else ast.sql()
        except Exception:
            continue
        rendered = True
        found |= called_in(text)
    if not rendered:
        raise UnreadableCalls(type(ast).__name__)
    return frozenset(found)


def called_in(text: str) -> frozenset[str]:
    """Every function name `text`, a statement as the source is handed it, calls (`called_names`)."""
    return frozenset(m.lower() for m in _CALLED.findall(text))

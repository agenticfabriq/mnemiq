from __future__ import annotations

import json
import logging

import threading
import time
import typing
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import duckdb
from pydantic import BaseModel, ValidationError

from mnemiq.agent.history import scope_history, vouched_history
from mnemiq.agent.loop import Agent, AgentAnswer
from mnemiq.metrics.step import LLMMetricStep
from mnemiq.agent.modes import DEFAULT_MODE, MODES, Mode, build_agent, card_styles, modes_for
from mnemiq.agent.route import Router, StaticRouter, UnknownMode
from mnemiq.assembly import build_components
from mnemiq.adapters import place
from mnemiq.adapters.base import NoConnectionInTime, SourceStoppedAnswering, StatementRefused
from mnemiq.authz.grants import UNAVAILABLE, AuthzProvider, DenyAll, FileAuthzProvider, GrantSet
from mnemiq.cache.store import L1Cache, NullCache, TwoTierCache
from mnemiq.config import DEFAULT_RETRIEVAL_K, Settings
from mnemiq.contract import HistoryTurn, IdentityContext, Snapshot
from mnemiq.contract.semantic import Place
from mnemiq.execute.runner import DEFAULT_TIMEOUT_S
from mnemiq.generate.prompts import cut_meaning
from mnemiq.llm.client import LLMClient
from mnemiq.llm.embeddings import Embedder, LLMEmbedder
from mnemiq.observability.answer_log import AnswerLog, build_answer_log
from mnemiq.observability.answer_log import engine_commit as read_engine_commit
from mnemiq.profiles import (Profile, ProfileFileError, UnknownProfile, load_profiles, may_pick, offered_to, profile_version,
                             resolved_view)
from mnemiq.progress import Emit, Stage, step
from mnemiq.semantic.retrieval import retrieve, without_its_own_correction
from mnemiq.semantic.ontology_index import OntologyIndex
from mnemiq.sql.decide_write import decide_write
from mnemiq.semantic.cards import build_cards
from mnemiq.semantic.starters import compose_starters
from mnemiq.semantic.definition_codes import stale_codes
from mnemiq.semantic.values import NoValueIndex, ValueIndex, shown
from mnemiq.semantic.withheld import filtered_scoped, unjoined_lookups, withheld_from
from mnemiq.sql.views import inventory_for
from mnemiq.sql.policy import AccessPolicy, build_access_policy
from mnemiq.sql.schema import column_types, visible_schema
from mnemiq.sql.verdict import ApprovedWrite
from mnemiq.enrichment.pipeline import VERSION_SCHEME
from mnemiq.store.bootstrap import init_store, store_cursor
from mnemiq.store.control import ControlUnavailable, resolve
from mnemiq.store.snapshot_store import load_snapshot
from mnemiq.superset.binding import NOT_ORACLE, UNREADABLE, BindingUnread, ConnectionNotBound
from mnemiq.superset.client import SupersetDenied, SupersetToolError
from mnemiq.superset.executor import (
    NoSourceConnection,
    SupersetCredentialMissing,
    SupersetReadOnly,
    superset_executor,
)
from mnemiq.superset.extension import SessionAnswer, session_binding
from mnemiq.superset.grants import FixedGrants, GrantsUnreadable, SupersetMisconfigured, resolve_grants
from mnemiq.superset.harvested import served_values, values_scoped
from mnemiq.superset.history import superset_history
from mnemiq.superset.names import stored_name, superset_name
from mnemiq.superset.settings import (
    SERVED_JOBS,
    SUPERSET_ORACLE_JOB,
    SUPERSET_SOURCE_JOB,
    SupersetSnapshotRefused,
    oracle_source,
    superset_dialect,
    use_superset_dialect,
)
from mnemiq.verify.judge import SemanticJudge
from mnemiq.verify.verifier import Verifier

if TYPE_CHECKING:
    from mnemiq.superset.client import DelegatedToken


logger = logging.getLogger(__name__)

# The refusal a write gets when it was not sent -- no connection to the source came free within the time it may
# wait, or the one its setup opened was refused, or other calls on the source, or a change to a table it reads, held it
# back until that time ran out -- so nothing of it ran.
WRITE_NOT_SENT = ("the source did not answer: no connection to it came free in time or could be opened, or other "
                  "calls on it or a change to a table held the write back, so the write was not sent; it may be sent "
                  "again")
# The refusal a write gets when the source stopped answering while it ran -- a connection its statement needed was
# refused -- or a table it read was rewritten there meanwhile, so its transaction was rolled back; but it had been sent,
# so what it set off outside the transaction may have happened, and no retry is promised.
WRITE_NOT_APPLIED = ("the source stopped answering while the write ran, or a table it read was rewritten there; its "
                     "transaction was rolled back, so it was not applied, but anything it set off outside the "
                     "transaction may have happened: check before sending it again")
# The refusal a write gets that the adapter's own check of it stopped. It does not say what stopped it, which can name what
# an access policy hides from the caller.
WRITE_REFUSED_UNSENT = ("mnemiq refused the write before it was sent: its check of what the write reads and writes on the "
                        "source did not pass, so nothing was written; the log says why")

# The modes Superset mode does not offer. A deployment in that mode has no agent for them, and its router refuses them.
_NOT_OFFERED_IN_SUPERSET_MODE = frozenset({"deep"})

# What the `superset:source` job of a snapshot enriched through Superset records, as JSON: the database and schema it
# was read from, the backend, and that no sample values were harvested.
_SUPERSET_SOURCE_FIELDS = frozenset({"database_id", "schema", "backend", "values"})

_NO_DELEGATION = ("Superset mode answers each request as the person whose verified token it carries, and this request "
                  "carries none")


class SnapshotMissing(RuntimeError):
    """No enriched snapshot in the store -- the source has not been indexed yet."""


class SnapshotElsewhere(SnapshotMissing):
    """The store's snapshot of a source was made from another database than the one connected to: none of this one."""


# The watcher (`Runtime.start_watcher`): how often it polls the control database for the published snapshot, and how
# long since it last confirmed it before a write is refused (a poll that hangs, against a paused server, only grows old).
WATCH_POLL_S = 2.0
WATCH_STALE_S = 30.0


class WriteNotVouched(RuntimeError):
    """Raised by the check a watched write hands its adapter (`before_send`), when the watcher stopped vouching for
    the write's snapshot while the write waited for a connection: the statement is not sent, and `Runtime.write`
    answers it as unavailable. Its message says why, for the log."""


class SnapshotUnavailable(RuntimeError):
    """No snapshot can be read now: the control database did not answer, or the store failed to read or holds one this
    engine cannot read. Raised where a snapshot is read: at boot, by a command, and by a request's own reload, which is
    refused rather than answered from a snapshot nothing vouches for; on /v1 it is a 503, never an empty schema that
    would read as no access. (With a watcher, requests read nothing themselves, and the watcher keeps the snapshot
    installed serving reads.) `MESSAGE` is the whole of what the caller is told; `reason`, which can name a version and
    a source, is for whoever logs it and, as a note, for the traceback of a boot or a command it stops."""

    MESSAGE = "mnemiq cannot serve a snapshot right now; try again later."

    def __init__(self, reason: str = "") -> None:
        super().__init__(self.MESSAGE)
        self.reason = reason or "no snapshot can be read"
        if reason:
            self.add_note(reason)


def _why(exc: BaseException) -> str:
    """What the log says about a snapshot that cannot be served: the reason one of mnemiq's refusals carries, else the
    exception's own message (`SnapshotMissing`'s names the version and the source)."""
    return getattr(exc, "reason", None) or str(exc)



@dataclass
class WriteResult:
    approved: bool
    target: str | None = None
    rows_affected: int | None = None
    refusal: str | None = None
    plan_sql: str | None = None
    target_sql: str | None = None
    # M51: the write as asked, before the row-filter rewrite -- what a caller is shown.
    asked_sql: str | None = None
    # What the access decision narrowed. `None` is "not evaluated", `[]` is "narrowed nothing".
    #
    # `rows_affected` is the reason this cannot be optional. A governed DELETE narrowed from 47
    # rows to 3 returns `approved=True, rows_affected=3` and reads as an ordinary success -- the
    # caller asked to delete 47 and is told 3, with nothing saying why. The decider has carried
    # this since `ApprovedWrite` gained it; the boundary dropped it, which is the same "done at the
    # layer I touched" the read path made twice.
    narrowed: list | None = None


@dataclass
class LoadedProfile:
    """One profile, built: its own model, settings and agents, over the runtime's shared source, store, cache and grants."""

    profile: Profile
    version: str
    settings: Settings
    modes: dict[str, Mode]
    agents: dict[str, Agent]
    fitter: Any
    # The model clients this profile calls, each once: its writer's, which its corrector, selector and prose share, and
    # its judge's when the judge has a client of its own. What `Runtime.usage` sums.
    clients: tuple[LLMClient, ...] = ()
    # Superset mode's dashboard planner, on this profile's writer client (`assembly.Components.planner`): a build asked
    # under this profile is planned by its model. None: built by hand.
    planner: Any = None
    # The reader of a dashboard change asked by chat, on the same client (`assembly.Components.interpreter`).
    interpreter: Any = None
    # The intent step of the panel's conversation, on the same client (`assembly.Components.intent`).
    intent: Any = None


@dataclass(frozen=True)
class Usage:
    """What a profile's model clients have spent since the runtime was built, as the server counted it."""

    calls: int
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class SearchResult:
    """`Runtime.search`'s answer: the tables retrieval put before the model, best first, and whether the prompt fits."""

    tables: list[str]
    fit: object = None  # PromptFit, None where the deployment fits nothing
    granted: frozenset[str] = frozenset()  # the tables the search's grants cover, by exact id, as retrieval matches


@dataclass
class Runtime:
    """The engine assembled once for product use (CLI, MCP). Distinct from eval's in-memory
    build_engine: this loads a *persisted* snapshot and connects a real source read-only. In
    Superset mode it connects none, and each request's statements run through Superset."""

    con: Any
    snapshot: Snapshot | None
    adapter: Any
    agent: Agent | None
    embedder: Embedder | None
    authz: AuthzProvider
    settings: Settings | None
    agents: dict[str, Agent] | None = None  # one per mode; None = single-agent (tests)
    modes: dict[str, Mode] | None = None  # what each agent was built from, `Settings.mode_settings` applied
    router: Router = field(default_factory=StaticRouter)
    loaded_versions: dict[str, str] = field(default_factory=dict)
    # The snapshot installed and the state it was installed for, as one pair, replaced in one assignment: what
    # `reload_if_stale` compares a request's resolution with and hands it, never `snapshot` and `loaded_versions` read
    # apart, which another request's install may have written one of. Set from them as the runtime is built.
    _installed: tuple[Snapshot | None, dict[str, str]] | None = field(default=None, init=False, repr=False,
                                                                       compare=False)
    # The watcher (`start_watcher`): its thread, the event that stops it, when it last heard the published snapshot
    # confirmed (time.monotonic), whether its latest poll did, the detail of a refusal it recorded (Superset mode, a
    # published snapshot it will not serve), and the trouble it last logged, so an outage is logged as it starts and
    # ends rather than on every poll.
    _watcher: threading.Thread | None = field(default=None, init=False, repr=False, compare=False)
    # Whether a watcher was ever started: from then on no request reads the pointer itself, whether or not the watcher
    # is still running, so no request's reload races a watcher's decisions (`_selected`).
    _watcher_started: bool = field(default=False, init=False, repr=False, compare=False)
    # Held while the watcher is started or its handles taken to stop it, and while a request's own reload decides it
    # may still change shared state and changes it: so the start and that change never interleave. Never held across a
    # database read, the Superset check or the advisories.
    # Made in `__post_init__`, which a runtime built without its constructor also runs.
    _lifecycle: threading.Lock | None = field(default=None, init=False, repr=False, compare=False)
    _stop_watching: threading.Event | None = field(default=None, init=False, repr=False, compare=False)
    _heard: float | None = field(default=None, init=False, repr=False, compare=False)  # None: never confirmed
    _last_poll_ok: bool = field(default=False, init=False, repr=False, compare=False)
    _refused: str | None = field(default=None, init=False, repr=False, compare=False)  # the refusal's detail
    _outage: str | None = field(default=None, init=False, repr=False, compare=False)  # what the watcher last logged

    def __post_init__(self) -> None:
        self._installed = (self.snapshot, self.loaded_versions)
        self._lifecycle = threading.Lock()
    sink: Any = None  # observability sink; None = NullSink (no record written)
    # A SECOND seam beside `sink`, not a widening of it. The metrics sink is a counter that wants
    # six scalars fast; this one batches, crosses a network to another product and may retry.
    # None = emit nothing, and the engine is byte-for-byte unchanged.
    trace_sink: Any = None
    # Fits each packet to the model's window before the agent sees it (M127); None = as retrieved.
    fitter: Any = None
    ontology: Any = None  # OntologyIndex reader; None = no question-time code resolution
    # The profiles this deployment loaded; `agents`, `modes` and `fitter` above are the default's. None: built by hand.
    profiles: dict[str, LoadedProfile] | None = None
    default_profile: str = "default"
    answer_log: AnswerLog | None = None  # one line per answer, for a deployment with no sink
    engine_commit: str | None = None
    # Superset mode's reader of the store's value index, held to the served source's rows (`ValueIndex`'s
    # `source_id`), and read by a request only through `served_values`. None: built by hand, or direct mode, whose
    # agents hold their own.
    value_index: ValueIndex | None = None
    # Where this reached each source as it connected, by source id: a newer snapshot is held to it. None: built by hand.
    places: dict[str, Place] | None = None

    @property
    def _superset_mode(self) -> bool:
        """Whether this runtime answers through Superset, as the settings it was built with say. A runtime built by
        hand with no settings, a stand-in for them, or none set at all, answers directly."""
        return getattr(getattr(self, "settings", None), "superset_mode", False) is True

    def _picked(self, profile: str | None, identity: IdentityContext) -> LoadedProfile | None:
        """The profile this request runs on. First, before any work: refused, it has cost nothing and shown nothing."""
        if self.profiles is None:
            if profile is None:
                return None
            raise UnknownProfile([])
        if profile is None:
            return self.profiles[self.default_profile]
        loaded = self.profiles.get(profile)
        if loaded is None or not may_pick(loaded.profile, identity):
            raise UnknownProfile(offered_to(identity, {n: lp.profile for n, lp in self.profiles.items()}))
        return loaded

    def usage(self, profile: str | None = None) -> Usage:
        """The calls and tokens of `profile` (the default when None), summed over its writer's client and its judge's,
        as `eval.engine.RunCost` sums an eval engine's. Another profile's calls are never in it."""
        loaded = (self.profiles or {}).get(profile or self.default_profile)
        if loaded is None:
            raise UnknownProfile(sorted(self.profiles or ()))
        return Usage(calls=sum(client.calls for client in loaded.clients),
                     prompt_tokens=sum(client.prompt_tokens for client in loaded.clients),
                     completion_tokens=sum(client.completion_tokens for client in loaded.clients))

    def reload_if_stale(self) -> Snapshot | None:
        """Hot-swap the in-memory snapshot when the shared version pointer has advanced to a
        version this replica already has locally, or when whether its metrics are withheld changes. No-op without a
        control DSN.

        Returns the snapshot for the state this call resolved, which `_reloaded` hands the request: the one installed for
        that state while nothing has changed, shared by every request and checked when it was installed, or else the one
        this call resolved and installs. Never a read of `self.snapshot` after the install: the reload is not
        serialised, and another request may install the one it resolved in between.

        In Superset mode a snapshot Superset mode will not serve raises `SupersetSnapshotRefused`, on every
        request until a snapshot it will serve is published: `ask`, `schema` and `scope` all call this there first.

        Once a watcher was started (`start_watcher`) a request reads nothing itself, whether or not it is still running:
        it gets the snapshot the watcher installed, or the refusal it recorded."""
        # Read as a runtime built for one door holds them, settings or a control database left out: nothing swaps.
        if not getattr(getattr(self, "settings", None), "control_dsn", None):
            return self.snapshot
        return self._selected()[0]

    def _selected(self) -> tuple[Snapshot | None, dict[str, str], threading.Thread | None]:
        """With a control database: the snapshot a request reads, the versions it was resolved with (so a write checks
        the publication of the snapshot it got, never of one another request installed since), and the watcher that
        supplied the pair: None when this request read the pointer itself, or when the watcher started for it is no
        longer running (then nothing confirms the pair, and `_unconfirmed` refuses a write)."""
        if self._watcher_started:
            # The watcher reads the control database; a request reads what it installed, or the refusal it recorded,
            # even with the watcher stopped (reads keep serving; `_unconfirmed` refuses writes). The refusal is read
            # first: the watcher installs a snapshot it serves before it clears one. A new exception each time: one
            # object raised to every request would gather their frames, and the tokens in them.
            if (detail := self._refused) is not None:
                raise SupersetSnapshotRefused(detail)
            snapshot, versions = self._installed
            watcher = self._watcher
            return snapshot, versions, watcher if watcher is not None and watcher.is_alive() else None
        try:
            snapshot, versions = self._resolve_and_install()
        except (SnapshotUnavailable, SupersetSnapshotRefused) as exc:
            logger.warning("%s, so this request is refused", _why(exc))
            raise
        return snapshot, versions, None

    def _resolve_and_install(self, *, by_watcher: bool = False) -> tuple[Snapshot | None, dict[str, str]]:
        """What `reload_if_stale` does with a control database and no watcher, and what the watcher does on each poll:
        read the published snapshot, and install it when its version or the metrics withheld from it changed (the
        Superset mode check, the advisories), else return the one installed for the same state; with the versions it
        was resolved with. A snapshot served this way clears a refusal recorded earlier, after it is installed."""
        read_at = time.monotonic()  # the pointer is read as of no earlier than this; never the load after it
        try:
            snapshot, versions = load_current_snapshot(self.settings, self.con)
        except ControlUnavailable as exc:
            raise SnapshotUnavailable(f"the control database's pointer read failed: {exc.reason}") from None
        except duckdb.Error as exc:
            # The store itself failing to read (a broken table, memory exhausted) is no snapshot to serve either. Its
            # class only: DuckDB's text can quote the store's paths and its SQL.
            raise SnapshotUnavailable(f"the store could not be read ({type(exc).__name__})") from None
        # Shared state (the installed pair, the confirmation, a refusal) is the watcher's alone once one was started: a
        # request's own read still in flight then serves that request and changes nothing shared. A request decides that
        # and makes its change under the lifecycle lock, so the watcher's start never falls between the two; once it
        # has started only the watcher changes shared state, and its polls need no lock.
        def publish(change) -> bool:
            if by_watcher:
                change()
                return True
            with self._lifecycle:
                if self._watcher_started:
                    return False
                change()
                return True

        served, served_versions = self._installed
        if served is not None and (stray := _elsewhere(self.settings, versions, self.places or {}, serving=served_versions)):
            return self._keep(stray, read_at, publish)
        moved = versions != served_versions
        before = _withheld(served_versions)
        if not moved and _withheld(versions) == before and _unpublished(versions) == _unpublished(served_versions):
            # Unchanged: every request shares the snapshot installed for this state, checked when it was installed,
            # rather than a copy each, and a row replaced under its version without changing either is not served.
            def confirm() -> None:
                self._confirmed(read_at)
                self._refused = None

            publish(confirm)
            return served, served_versions
        # Every install is checked, one for its metrics alone included: a row replaced under its version can differ
        # in what the check reads.
        if self._superset_mode and (refusal := _superset_swap_refusal(snapshot, self.settings)) is not None:
            # Held to the rule boot holds the first snapshot to, and to the dialect boot set from it. The snapshot
            # already serving is kept in memory but answers nothing: this request is refused, on every door,
            # rather than answered from a snapshot that may hold sample values, or from the one it was published
            # to replace. Why goes to the log (once per refused request, or once by the watcher), and the person is told
            # mnemiq's sentence.
            refused = SupersetSnapshotRefused(refusal)
            refused.read_at = read_at  # heard, and refused: the watcher records both together (`_poll`)
            refused.reason = (f"Superset mode will not serve the snapshot published for source {snapshot.source_id!r}: "
                              f"{refusal}")
            raise refused
        def install() -> None:
            self._installed = (snapshot, versions)
            self.snapshot = snapshot
            self.loaded_versions = versions
            # Confirmed with the snapshot it confirms installed, and before the advisories below, which can take
            # seconds; a refusal recorded earlier is cleared only now, with a snapshot served in its place.
            self._confirmed(read_at)
            self._refused = None

        if not publish(install):
            return snapshot, versions
        _say_withheld(_withheld(versions), before)
        # Every install re-runs the advisories below, not only one with a new version: metrics withheld or served again
        # change what the prompt-window and cut-meaning advisories read, and a row an earlier engine keyed can be
        # replaced under its key with other content, installed because only the reason its metrics are withheld changed.
        # Re-run every advisory whose SUBJECT is the snapshot, because the snapshot is
        # exactly what just changed. A replica that booted healthy and swapped to one whose
        # view discovery failed would report lineage 'unknown' on every answer reading a
        # view, under a boot log that said otherwise; `warn_unfiltered_dependents` reads
        # `snapshot.relationships` and drifts the same way, so a swap that brings new
        # dependent tables off a role's tenancy axis is the same silence one advisory over.
        # Only on an actual SWAP: announcing on every read would be the wallpaper the disclosure split exists to avoid.
        # Both are silent when the new snapshot is fine. The function advisory needs no equivalent: its subject is the
        # adapter, which a reload does not replace.
        #
        # COST, stated rather than discovered: `_warn_policy_advisories` is boot-shaped work.
        # `FileAuthzProvider.grants_for` re-reads the policy file per declared role, and `warn_unfiltered_dependents`
        # walks parents over `snapshot.relationships` for every granted table. `_warn_prompt_window` adds one POST to
        # the chat server's `/tokenize` after building the largest prompt from the new snapshot for each distinct role
        # grant (and the configured identity), the server call held to 15 seconds (`DEADLINE_S` in `mnemiq.llm.window`).
        # A running server pays it on the watcher's thread, once per install and on no request; a runtime with no
        # watcher (a one-shot command) pays it on the read that observes the change.
        _warn_view_inventory(snapshot, _acknowledged(self.settings))
        _warn_cut_meaning(snapshot)
        _warn_stale_codes(snapshot, self.con, self.authz, superset=self._superset_mode)
        self._warn_prompt_windows(snapshot)
        if not self._superset_mode:  # Superset mode holds no access policy to advise on
            _warn_policy_advisories(self.authz, snapshot)
            _warn_unjoined_lookups(snapshot)
        return snapshot, versions

    def _keep(self, stray: dict[str, str], read_at: float, publish) -> tuple[Snapshot | None, dict[str, str]]:
        """The snapshot installed, kept in place of one published for another database: each source in `stray`, with why. As on
        a replica that does not hold the published snapshot, it is served without metrics, and no write is decided on it."""
        served, served_versions = self._installed
        if {source_id: _unpublished(served_versions).get(source_id) for source_id in stray} == stray:
            publish(lambda: self._confirmed(read_at))
            return served, served_versions
        kept = ResolvedVersions(served_versions)
        kept.made_from = getattr(served_versions, "made_from", {})
        kept.unpublished = {**_unpublished(served_versions), **stray}
        kept.withheld = {**_withheld(served_versions),
                         **dict.fromkeys(stray, "the snapshot published for it was made from another database")}
        served = served.model_copy(update={"metrics": []})

        def install() -> None:
            self._installed = (served, kept)
            self.snapshot, self.loaded_versions = served, kept
            self._confirmed(read_at)

        if publish(install):
            for why in stray.values():
                logger.warning("The snapshot published is not served: %s\nThe one of the database this server is connected to stays, "
                               "and no write is decided on it.", why)
            _say_withheld(kept.withheld, _withheld(served_versions))
        return served, kept

    def _confirmed(self, read_at: float) -> None:
        """The published snapshot is confirmed as of `read_at`, its decision made: a watcher's age bound counts from
        here. Harmless with no watcher, which reads neither."""
        self._heard, self._last_poll_ok = read_at, True

    def _unconfirmed(self) -> str | None:
        """Why a write cannot be decided or sent now, for the log, or None: with a watcher running, its latest poll
        failed or its last confirmation is older than `WATCH_STALE_S` (a poll that hangs only grows old)."""
        if not self._watcher_started:
            return None  # a request's own reload vouches for its snapshot
        if not self._watching():
            return "the snapshot watcher is not running, so nothing confirms the published snapshot"
        if self._heard is None:
            return "the watcher has not yet confirmed the published snapshot"
        age = time.monotonic() - self._heard
        if not self._last_poll_ok:
            return f"the watcher's latest poll failed, and it last confirmed the published snapshot {age:.0f} s ago"
        if age > WATCH_STALE_S:
            return f"the watcher last confirmed the published snapshot {age:.0f} s ago"
        return None

    def _unvouched(self, served: Snapshot | None, supplier: threading.Thread | None) -> str | None:
        """Why a write decided against `served`, the snapshot `supplier` handed it (None: its own reload), may not be
        sent now, for the log, or None: the watcher does not confirm the published snapshot (`_unconfirmed`); it started
        after this write read its own; the watcher that supplied it is gone; or it has installed another since. Run
        before the adapter is called, and by the adapter right before the statement is sent (`before_send`)."""
        why = self._unconfirmed()
        if why is None and supplier is None and self._watcher_started:
            why = "the watcher started while it was being decided, and it confirmed no snapshot this write read"
        if why is None and supplier is not None and (self._watcher is not supplier or not supplier.is_alive()):
            why = "the watcher that supplied its snapshot stopped while it was being decided"
        if why is None and supplier is not None and self._installed[0] is not served:
            why = "the watcher installed a newer snapshot while it was being decided"
        return why

    def _watching(self) -> bool:
        watcher = getattr(self, "_watcher", None)
        return watcher is not None and watcher.is_alive()

    def start_watcher(self, interval_s: float | None = None) -> "Runtime":
        """Watch the published snapshot from a thread of this runtime's own, polling the control database every
        `interval_s` (`WATCH_POLL_S`), so that no request reads it: what a long-running server does after it is built,
        before it serves a request. Once per runtime: a second start, running or stopped, raises, so no watcher is ever
        replaced while requests are in flight. No-op without a control database. The thread is a daemon: a poll stuck
        in a connect or a query never keeps the process from exiting. Returns the runtime."""
        if not getattr(getattr(self, "settings", None), "control_dsn", None):
            return self
        with self._lifecycle:
            return self._start_watcher(interval_s)

    def _start_watcher(self, interval_s: float | None) -> "Runtime":
        """`start_watcher`, under the lifecycle lock: the check, the mark and the launch are one step."""
        if self._watcher_started:
            raise RuntimeError("this runtime's snapshot watcher was already started; a runtime starts one, once")
        # Its confirmation is the one it holds: the boot read's (`build_runtime`), or none for a runtime built some other
        # way, whose writes wait for its first poll. Starting confirms nothing, and clears no refusal a poll recorded:
        # only a poll that serves a snapshot does.
        self._outage = None
        self._watcher_started = True
        self._stop_watching = threading.Event()
        interval = WATCH_POLL_S if interval_s is None else interval_s
        self._watcher = threading.Thread(target=self._watch, args=(interval, self._stop_watching),
                                         name="mnemiq-snapshot-watcher", daemon=True)
        self._watcher.start()
        return self

    def stop_watcher(self, timeout_s: float = 10.0) -> bool:
        """Stop the watcher, for good, and wait for its current poll, at most `timeout_s`; whether it has ended. Reads
        keep serving the snapshot installed and writes are refused, since nothing confirms it; no request reads the
        pointer itself, and no watcher is started again (`start_watcher`). For shutdown and tests. A poll still running
        past the timeout keeps it watching until it returns."""
        with self._lifecycle:
            watcher, stop = self._watcher, self._stop_watching
        if watcher is None or stop is None:
            return True
        stop.set()
        watcher.join(timeout_s)
        if watcher.is_alive():
            return False
        self._watcher = self._stop_watching = None
        return True

    def _watch(self, interval_s: float, stop: threading.Event) -> None:
        try:
            while not stop.wait(interval_s):
                self._poll()
        finally:
            if not stop.is_set():
                logger.error("the snapshot watcher stopped: reads keep serving the snapshot installed, and writes are "
                             "refused until the server is restarted")

    def _poll(self) -> None:
        """One look at the published snapshot, off every request: install a newer one, or record why none can be
        confirmed. A refusal (Superset mode) is recorded with the snapshot it refuses left uninstalled; a snapshot served
        is installed before a recorded refusal is cleared. Trouble is logged as it starts or changes, never per poll."""
        try:
            self._resolve_and_install(by_watcher=True)
        except SupersetSnapshotRefused as exc:
            # Its detail alone: requests raise one of their own from it (`reload_if_stale`).
            self._refused = exc.detail
            self._confirmed(getattr(exc, "read_at", time.monotonic()))
            self._trouble(_why(exc), "requests are refused until a snapshot Superset mode serves is published")
        except (SnapshotUnavailable, SnapshotMissing) as exc:
            self._last_poll_ok = False
            self._trouble(_why(exc), "reads keep serving the snapshot installed, and writes are refused until it can")
        except Exception as exc:  # noqa: BLE001 -- the watcher outlives any one poll
            self._last_poll_ok = False
            self._trouble(f"its poll failed ({type(exc).__name__})",
                          "reads keep serving the snapshot installed, and writes are refused until a poll succeeds")
        else:
            if self._outage is not None:
                logger.info("the watcher confirms the published snapshot again; requests are served and writes decided")
                self._outage = None

    def _trouble(self, why: str, then: str) -> None:
        if why != self._outage:
            logger.warning("the watcher cannot serve the published snapshot: %s; %s", why, then)
            self._outage = why

    def control_status(self) -> dict | None:
        """What `/healthz` reports once a watcher was started: whether it is still running (one that stopped leaves reads
        serving the snapshot installed and writes refused), how long since it last confirmed the published snapshot,
        whether writes are refused for it (`stale`), whether its latest poll succeeded, whether it holds a refusal
        (Superset mode will not serve the snapshot published, so every request is refused), and whether this replica
        serves the published version (it may not hold it yet; reads go on, writes wait). None with no watcher."""
        if not self._watcher_started:
            return None
        watcher = self._watcher
        heard = None if self._heard is None else time.monotonic() - self._heard
        watching = watcher is not None and watcher.is_alive()
        unpublished = bool(_unpublished(self._installed[1]))
        return {"watching": watching, "heard_s_ago": None if heard is None else round(heard, 1),
                "stale": (not watching or heard is None or heard > WATCH_STALE_S or not self._last_poll_ok
                          or unpublished),
                "last_poll_ok": self._last_poll_ok, "refused": self._refused is not None,
                # Unknown before a confirmation; not while a refusal holds back the snapshot published.
                "serves_published": None if self._heard is None else not unpublished and self._refused is None}

    def _warn_prompt_windows(self, snapshot: Snapshot) -> None:
        """The prompt-window advisory for `snapshot`, under each profile's settings, or the deployment's."""
        for settings, profile in ([(lp.settings, lp.profile) for lp in self.profiles.values()] if self.profiles
                                  else [(self.settings, None)]):
            _warn_prompt_window(settings, self.con, snapshot, getattr(self, "adapter", None),
                                self.authz, _acknowledged(self.settings), profile)

    def _card_style(self, mode: str, picked: LoadedProfile | None = None) -> str:
        """The schema form this mode's prompt carries."""
        modes, settings = (picked.modes, picked.settings) if picked else (self.modes, self.settings)
        own = (modes or {}).get(mode)
        if own is not None and own.card_style:
            return own.card_style
        return settings.card_style if settings else "cards"

    def _source_id(self) -> str:
        """The id this runtime is actually answering FOR.

        The SNAPSHOT's, not `settings.source_id`. `load_current_snapshot` keys on `specs[0].id`, so
        a one-entry manifest naming `warehouse` loads and answers over `warehouse` while
        `settings.source_id` is still its default `acme` -- and every audit trace and metric was
        recorded under `acme`. The resolver's whole point is that the manifest id survives end to
        end, and it survived as far as the snapshot and then stopped.

        Attribution is the part that matters: a trace is evidence about WHICH source answered, and
        a wrong id there is not a cosmetic label, it is the audit record naming the wrong database.
        """
        if self.snapshot is not None and self.snapshot.source_id:
            return self.snapshot.source_id
        return (self.settings.source_id if self.settings else None) or "unknown"

    def _retrieve(self, question: str, identity, authz, grants, settings, name: str, picked, snapshot, served):
        """The packet `ask` retrieves, and `search` with it: one call, so the table-search check scores exactly what
        answering reads (the two doors, M81). `snapshot` is the one the request reads (`_served`)."""
        # `served` is the request's whole snapshot, which alone says, in direct mode, the tables whose examples it is
        # never offered (`withheld_from`): the one shown has the lookup-grounded code lists that say so taken out.
        return retrieve(
            self.con, question, identity, authz, self.embedder,
            # The default lives on the Settings field, not here. It was written out as a
            # literal 12 and silently kept the old value when the measured default moved
            # to 24 -- a second copy of a number is a second thing to forget.
            k=settings.retrieval_k if settings else DEFAULT_RETRIEVAL_K,
            table_facts=snapshot.table_facts if snapshot else (),
            # Both doors pass this or the eval measures a prompt form `ask` cannot emit
            # -- the M81 shape the two-doors guard exists to catch, which it did.
            card_style=self._card_style(name, picked),
            dialect=getattr(self.adapter, "dialect", None),
            # Definitions ride with the snapshot: the glossary channel had no runtime
            # producer until the ontology digest, so this stayed unfed from Plan 08 until SP1.
            definitions=snapshot.definitions if snapshot else (),
            # Certified metrics and dimensions were appended to the snapshot by
            # `apply_certified` and passed to nothing -- five of the fs corpus's twenty-eight
            # records reaching the model not at all, and the five carrying the most explicit
            # meaning.
            metrics=snapshot.metrics if snapshot else (),
            dimensions=snapshot.dimensions if snapshot else (),
            columns=snapshot.columns if snapshot else (),
            ontology_index=self.ontology,
            # M4: lets retrieve re-render each card against this identity's column policy.
            snapshot=snapshot,
            grants=grants,
            # None in Superset mode on purpose: its snapshot and value index are already scoped by Superset's own rule
            # (`values_scoped`, `served_values`) and it serves no example; and None with no snapshot loaded, which
            # leaves nothing to work the predicate out from.
            withheld=None if self._superset_mode or served is None else withheld_from(served, grants),
            corrections_min_similarity=settings.corrections_min_similarity if settings else None,
        )

    def _reloaded(self) -> Snapshot | None:
        """The snapshot a request reads, read once, after the reload: an answer's or the schema's grants, value index
        and scoping are all handed this one reference (asks, `scope` and `schema`). The reload is not serialised and
        resolving the grants waits on Superset, so a snapshot swapped in by another request meanwhile is never read by
        such a request: its grants were decided for this snapshot alone. The one this request's reload resolved, never
        `self.snapshot` read after it, which another request may have replaced."""
        return self.reload_if_stale()

    def _served(self, grants: GrantSet, snapshot: Snapshot | None, *, shown: bool = False) -> Snapshot | None:
        """`snapshot`, the request's (`_reloaded`), as a request under `grants` reads it, every reader of it handed
        this one, with what the request may not use of what enrichment read from rows taken out: in Superset mode as
        Superset's answers withhold it (`values_scoped`), and in direct mode as the grants' row filters do
        (`filtered_scoped`, which is `snapshot` itself where they filter no row). With `shown`, the one the request
        shows a person or the model: its cards, schema and starters; without, the one it decides with."""
        if snapshot is None:
            return None
        if self._superset_mode:
            return values_scoped(snapshot, grants, shown=shown)
        return filtered_scoped(snapshot, grants, shown=shown)

    def search(self, question: str, identity: IdentityContext, profile: str | None = None) -> SearchResult:
        """What `ask` would put before the model for `question`, without asking it: the tables retrieval ranks, best
        first, and whether the fitted prompt fits the window (`PromptFitter.measure`). The table-search check's door.
        Direct mode only: in Superset mode retrieval waits on the person's own token."""
        if self._superset_mode:
            raise ValueError("search needs a direct deployment: in Superset mode answering asks as the person")
        picked = self._picked(profile, identity)
        name = self.router.route(question, None)
        settings, fitter = (picked.settings, picked.fitter) if picked else (self.settings, self.fitter)
        grants = self.authz.grants_for(identity)
        served = self._reloaded()
        # The snapshot `ask` shows the model, so the fit measured is of the prompt `ask` sends.
        snapshot = self._served(grants, served, shown=True)
        packet = self._retrieve(question, identity, self.authz, grants, settings, name, picked, snapshot, served)
        packet.history = scope_history(None, grants.fingerprint)
        fit = (fitter.measure(packet, snapshot, grants, card_style=self._card_style(name, picked))
               if fitter is not None else None)
        return SearchResult(tables=[c.object_id for c in packet.cards], fit=fit, granted=frozenset(grants.objects))

    def ask(
        self,
        question: str,
        identity: IdentityContext,
        mode: str | None = None,
        emit: Emit | None = None,
        history: list[HistoryTurn] | None = None,
        profile: str | None = None,
        *,
        delegation: DelegatedToken | None = None,
        graded: str | None = None,
    ) -> AgentAnswer:
        """Answer `question` for `identity`.

        `graded` is the id of the eval case the question is, when the answer is to be graded: a correction kept from
        that case, or of that question, holds the answer, and is not shown.

        In Superset mode every statement of this request runs through Superset as the person whose verified token
        `delegation` is, on an adapter built for this request alone, and what they may read is what Superset says when
        asked as them. A request with no token is refused before any work. One that Superset refuses at any point, its
        token (`SupersetRefusedCaller`), its roles (`SupersetPermissionDenied`) or without saying why
        (`SupersetDenied`), raises that refusal, never an answer; a refusal of the token outranks the others. In direct
        mode `delegation` is not read."""
        superset = self._superset_mode
        if superset and delegation is None:
            raise SupersetCredentialMissing(_NO_DELEGATION)
        # Route first: an unknown profile or mode fails before any work.
        picked = self._picked(profile, identity)
        name = self.router.route(question, mode)
        agents, settings, fitter = ((picked.agents, picked.settings, picked.fitter) if picked
                                    else (self.agents, self.settings, self.fitter))
        agent = (agents or {}).get(name, self.agent)
        # A question too long to read whole is declined before any work that can fail or wait on a server: the
        # snapshot reload (the control database, and on a swap the window count), retrieval (which embeds it) and
        # the fit (which counts it). It is still recorded as an answer (M147).
        if superset:
            # Built before anything is asked of Superset, and calling nothing itself.
            adapter = superset_executor(self.settings, delegation)
            # Superset's grants are themselves work that waits on a server, so a question too long to read is
            # declined before they are asked for. No grants were resolved for it, and the answer claims none.
            if (declined := agent.decline_if_too_long(question)) is not None:
                return self._record(declined, name, UNAVAILABLE, identity, question, None,
                                    time.perf_counter(), picked)
            served = self._reloaded()
            started = time.perf_counter()
            # What this person may read, as Superset decides when asked with their token: resolved once and handed to
            # everything that follows, as direct mode resolves the access policy's grants. On Oracle, once their
            # session is shown to be the snapshot's (`bound`), before anything else of theirs is asked of Superset.
            grants = self._superset_grants(adapter, served)
            authz = FixedGrants(grants)
            # The value index this request may read: the snapshot's own harvested values of the tables whose values
            # its grants show, and none for a snapshot that harvested none (`served_values`).
            agent = agent.with_adapter(adapter).with_values(served_values(self.value_index, served, grants))
        else:
            # ONE resolution per question, handed to everything below (M13). The provider may re-read
            # its policy file per call, so asking twice let retrieval scope the cards against one
            # version of it and the agent decide against another, within one request.
            grants = self.authz.grants_for(identity)
            authz = self.authz
            if (declined := agent.decline_if_too_long(question)) is not None:
                return self._record(declined, name, grants, identity, question, None,
                                    time.perf_counter(), picked)
            served = self._reloaded()
            started = time.perf_counter()
        # Every reader of the snapshot below reads one of these, both the request's, which hold only what this request
        # may use of what enrichment read from rows (`_served`): the one the cards show, and the one the history and the
        # answer decide with.
        snapshot = self._served(grants, served)
        shown = self._served(grants, served, shown=True)
        if graded is not None and shown is not None:
            shown = without_its_own_correction(shown, graded, question)
        with step(emit, Stage.RETRIEVE, mode=name):
            packet = self._retrieve(question, identity, authz, grants, settings, name, picked, shown, served)
        if superset:
            # No few-shot example is served, whatever the store holds: an example's SQL can carry a literal read with
            # another credential, outside Superset's row rules, and the store keeps examples under any source id.
            # Enrichment through Superset writes none of its own.
            packet.examples, packet.corrections = [], []
            # No row the client sent back is kept. The newest turn with SQL is decided again under these grants, with
            # the answering agent's own value index and fan-out setting, and run again through this request's adapter
            # within the answer statement's time limit, so "it" in a follow-up names rows this person may read now.
            packet.history = superset_history(vouched_history(history, snapshot), grants=grants, snapshot=snapshot,
                                              adapter=adapter,
                                              timeout_s=agent.timeout_s, values=agent.values,
                                              guard_fanout=agent.guard_fanout)
        else:
            # The examples came from the store's index, drawn only from tables the grants' row filters withhold nothing
            # of (`_retrieve`). Scoped against THIS identity's boundary, never the one that produced the turn.
            packet.history = scope_history(vouched_history(history, snapshot), grants.fingerprint)
        # After the history, which the prompt carries too; before the agent, so the generator, the
        # corrector and the judge all read the cards the window has room for (M127).
        if fitter is not None:
            packet = fitter.fit(packet, shown, grants, card_style=self._card_style(name, picked))
        answer = agent.answer(packet, snapshot, grants, identity, emit=emit)
        if superset and (refused := adapter.terminal_refusal) is not None:
            # Superset refused the person during the answer, reading the function inventory, at the proof, or running
            # the statement: their token, their roles, or without saying why. The agent read that as a source that did
            # not answer and would tell the person to try again, which cannot help: every retry meets the same refusal.
            # So the request ends as that refusal, as it does when the grants or the history meet it.
            logger.warning("Superset refused this request (%s) while it was answered; the request ends here",
                           type(refused).__name__)
            raise refused
        return self._record(answer, name, grants, identity, packet.question, packet, started, picked, served=served)

    def _record(self, answer: AgentAnswer, name: str, grants, identity: IdentityContext, question: str,
                packet, started: float, picked: LoadedProfile | None = None, *,
                served: Snapshot | None = None) -> AgentAnswer:
        """Stamps the answer with its mode, grants and profile, and records it once in each sink. `served` is the
        snapshot the request read (None for one declined before it read any): the watcher may install another while
        the model writes, and the trace names the certified versions the answer could use, not the newer one's."""
        answer.mode = name
        answer.grant_fingerprint = grants.fingerprint
        answer.engine_commit = self.engine_commit
        # What a follow-up replaying this answer is vouched by: the snapshot's version, where its key covers the
        # metrics' definitions, and every metric the SQL may depend on.
        answer.snapshot_version = (served.version if served is not None and served.version_scheme >= VERSION_SCHEME
                                   else None)
        answer.metric_dependencies = tuple(sorted(
            {use.id for use in answer.metrics}
            | {metric.id for metric in (getattr(packet, "metrics", None) or ())}
            | {metric for turn in (getattr(packet, "history", None) or ()) for metric in (turn.metrics or ())}))
        if picked is not None:
            answer.profile = picked.profile.name
            answer.profile_version = picked.version
            answer.model = picked.settings.llm_model
        if self.answer_log is not None:
            self.answer_log.record_answer(answer, question, (time.perf_counter() - started) * 1000)
        if self.trace_sink is not None:
            # One governed trace per answer. Fail-soft by the same contract as the metrics sink --
            # a Verity outage cannot stop mnemiq answering -- and the payload is built from the
            # tier table inside the emitter, never from this event, so a field nobody classified
            # cannot ship.
            from mnemiq.observability.trace_sink import AnswerEvent

            event = AnswerEvent(
                source_id=self._source_id(),
                question=question,
                identity=identity,
                answer=answer,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                packet=packet,
            )
            # What the SNAPSHOT holds; the emitter intersects it with what the PACKET selected, so
            # the trace names what the answer USED rather than what was available to it.
            event.certified_refs = served.certified_refs if served else []
            try:
                self.trace_sink.record_answer(event)
            except Exception as exc:  # never into the caller's answer
                logger.warning("trace emit failed; answer unaffected: %s", exc)

        if self.sink is not None:  # observability loop: one fail-soft record per answer
            from mnemiq.observability.metrics import AnswerRecord

            self.sink.record(
                self._source_id(),
                AnswerRecord(deferred=answer.deferred, cached=answer.cached,
                             total_ms=(time.perf_counter() - started) * 1000, mode=name,
                             failed=answer.failed, reason_code=answer.reason_code,
                             prose_failed=answer.prose_failed),
            )
        return answer

    def schema(self, identity: IdentityContext, *, delegation: DelegatedToken | None = None) -> list[dict]:
        """The tables and cards this identity may see, scoped by TABLE and by COLUMN. In Superset mode, what Superset
        says the person whose token `delegation` is may read."""
        grants, served = self._grants_for(identity, delegation)
        return self._cards(grants, self._served(grants, served, shown=True))

    def scope(self, identity: IdentityContext, *, delegation: DelegatedToken | None = None) -> dict:
        """Everything an opening screen needs: the cards in scope, and the questions to offer.

        Both from **one** grant resolution. Two would let the panel and the starters answer to
        different versions of the policy file within a single request -- the divergence M13
        describes, which is cheap to avoid here and awkward to detect later. In Superset mode that
        resolution is Superset's, asked with `delegation`, as `schema` asks it.
        """
        grants, served = self._grants_for(identity, delegation)
        snapshot = self._served(grants, served, shown=True)
        starters: list[str] = []
        if snapshot is not None:
            starters = compose_starters(snapshot, grants, build_access_policy(snapshot, grants))
        return {"tables": self._cards(grants, snapshot), "starters": starters}

    def _grants_for(self, identity: IdentityContext,
                    delegation: DelegatedToken | None) -> tuple[GrantSet, Snapshot | None]:
        """`identity`'s grants under the access policy, or in Superset mode what Superset says the person whose token
        `delegation` is may read, asked through an adapter built for this request; and the snapshot they were decided
        for, the one the request reads. Both modes reload the snapshot first, as `ask` does, so that the schema, the
        opening screen and the answers are read from the snapshot the shared pointer publishes; in Superset mode a newer
        one it will not serve refuses them all. Superset mode refuses a request with no token before asking anything."""
        if not self._superset_mode:
            # The snapshot first, then the grants: an operator revokes, then publishes, so a request never pairs grants
            # from before a revocation with a snapshot from after it.
            served = self._reloaded()
            return self.authz.grants_for(identity), served
        if delegation is None:
            raise SupersetCredentialMissing(_NO_DELEGATION)
        served = self._reloaded()
        return self._superset_grants(superset_executor(self.settings, delegation), served), served

    def build_profile(self, profile: str | None, identity: IdentityContext) -> LoadedProfile:
        """The profile a build runs under (the default when None): its planner plans the build, and its settings
        decide the plan and every step. Picked as `ask` picks a profile, first, before any work, at the start and at
        each step again, so a profile no longer offered to this identity, or gone, refuses the step as `ask` refuses
        it (`UnknownProfile`)."""
        picked = self._picked(profile, identity)
        if picked is None or picked.planner is None:
            raise RuntimeError("this runtime was built with no profile planner, so it plans no build")
        return picked

    def builder_grants(self, adapter) -> tuple[GrantSet, Snapshot | None]:
        """What the builder whose token `adapter` carries may read, as Superset says when asked as them, and the
        snapshot that was decided for: the grants a build is planned and checked under, read once per request, and on
        Oracle only once the builder's session is shown bound (`require_bound`), and the snapshot the build reads, the
        one the request reads (`_reloaded`). The snapshot is reloaded first, as `ask` reloads it, so a build and an
        answer read one snapshot, and a newer one Superset mode will not serve refuses both."""
        if not self._superset_mode:
            raise RuntimeError("only Superset mode builds dashboards")
        served = self._reloaded()
        return self._superset_grants(adapter, served), served

    def bound(self, adapter, snapshot: Snapshot | None = None) -> str | None:
        """None when Superset's session for the person whose token `adapter` carries runs their statements as the schema
        the snapshot was read from, on its service; else, when it is not bound, why not, in words for the log. On
        PostgreSQL None, and nothing is asked.

        On Oracle the extension's `session_binding` is asked as the person, through `adapter`, the one their request
        runs on (`extension.session_binding`), for the database the adapter runs on and the service and schema the
        snapshot's `superset:oracle` job records. Asked once per request: a bound answer marks `adapter` bound to that
        database, service and schema (`mark_bound`), which releases its calls and answers a later question of the same
        request only while the snapshot still names them; a mark for another is not trusted, and holds the adapter
        until asked again. The next request, on an adapter of its own, asks again, so nothing is kept between
        requests, a refusal included.

        Any answer but bound or not raises what it is, the person held: the tool could not read the session
        (`BindingUnread`, 503); the database is not Oracle (`SupersetMisconfigured`, 503); Superset does not show the
        person the database (`SupersetDenied`, 403); an answer mnemiq cannot read (`SupersetToolError`, 503); an
        extension without the tool (`ExtensionOutdated`) or none (`ExtensionMissing`). Superset not answering and a
        refusal of the person raise as themselves.

        `snapshot` is the request's (`_reloaded`), the one its grants are decided for; the served one where none is
        given."""
        if superset_dialect() != "oracle":
            return None
        snapshot = self.snapshot if snapshot is None else snapshot
        job = next((job for job in (snapshot.jobs if snapshot else []) if job.id == SUPERSET_ORACLE_JOB), None)
        source = oracle_source(job.detail) if job is not None else None
        if source is None:
            adapter.mark_bound(None)
            return "the snapshot served records no Oracle service and schema it was read from"
        asked = (adapter.database_id, source.service, source.schema)
        if adapter.bound_to == asked:
            return None
        adapter.mark_bound(None)  # a mark for another database, service or schema is not this one
        answer = session_binding(adapter.client, database_id=asked[0], service=asked[1], schema=asked[2])
        if answer is SessionAnswer.BOUND:
            adapter.mark_bound(asked)
            return None
        if answer is SessionAnswer.NOT_BOUND:
            return (f"Superset's session for this person on database {asked[0]} does not log in as {asked[2]!r}, keep "
                    f"it as its current schema and reach service {asked[1]!r}, as the snapshot was read")
        raise _binding_ended(answer, asked[0])

    def require_bound(self, adapter, snapshot: Snapshot | None = None) -> None:
        """Return when `bound` says the session of `adapter`'s person is the snapshot's (`snapshot`, the request's, or
        the served one where none is given); else raise `ConnectionNotBound`, why logged. Every door asks it before
        anything else of the request is asked of Superset: the grants (`_superset_grants`), and a build's confirm before
        it reads the dashboard."""
        if (refusal := self.bound(adapter, snapshot)) is not None:
            logger.warning("Superset mode answers nothing for this person: %s", refusal)
            raise ConnectionNotBound(refusal)

    def _superset_grants(self, adapter, snapshot: Snapshot | None) -> GrantSet:
        """What Superset says the person whose token `adapter` carries may read of `snapshot`, the request's: on Oracle
        once their session is shown bound (`require_bound`; `ConnectionNotBound` otherwise, before anything else of
        theirs is asked). Raises `GrantsUnreadable` when that could not be read from Superset: every door refuses then,
        rather than show an empty schema or defer with the access policy's wording, since Superset mode holds no
        policy."""
        self.require_bound(adapter, snapshot)
        grants = resolve_grants(adapter, snapshot)
        if not grants.available:
            raise GrantsUnreadable()
        return grants

    def _cards(self, grants, snapshot) -> list[dict]:
        """M4: this filtered on `oid in grants.objects` alone -- table level -- while promising
        that metadata never leaks. The stored card is rendered once at enrich time from the whole
        snapshot, so a granted table's card listed every column including denied ones, with their
        pii_level and their harvested coded values. The card is re-rendered per identity now; the
        stored one stays identity-independent because it is what gets embedded and indexed. `snapshot` is the one the
        request reads (`_served`).
        """
        if snapshot is None:
            # Nothing to scope a card against, so no card is served: the stored one is unscoped (M274).
            return []
        with store_cursor(self.con) as store:  # a request's own: requests share the store's connection
            rows = store.execute("SELECT object_id, card FROM semantic_object").fetchall()
        allowed = grants.objects
        scoped = {
            card.object_id: card.text
            for card in build_cards(snapshot, policy=build_access_policy(snapshot, grants))
        }
        # Only the scoped re-render: an indexed table the current snapshot no longer holds is left out, never served
        # as its stored, whole-snapshot card (M274).
        return [{"object_id": oid, "card": scoped[oid]} for oid, _ in rows if oid in allowed and oid in scoped]

    def write(self, sql: str, identity: IdentityContext) -> WriteResult:
        """Governed write: the caller supplies SQL; the decider screens it, then it executes
        only if a write grant exists AND the source is attached read-write. Two locks.

        Superset mode is read-only and refuses every write before reading it."""
        if self._superset_mode:
            raise SupersetReadOnly()
        writes_enabled = bool(self.settings and self.settings.write_enabled)
        if not writes_enabled:
            # The decider's own first refusal, before the snapshot is read: a deployment that takes no writes pays no
            # reload to say so.
            verdict = decide_write(sql, {}, self.authz.grants_for(identity), policy=AccessPolicy(), writes_enabled=False)
            return WriteResult(approved=False, refusal=verdict.message, target=verdict.subject)
        # The snapshot the reload resolves, as every read door reads it, then the grants (as `_grants_for` orders
        # them): a write is decided against its views and column types. A control database that does not answer, or a
        # store that no longer holds the snapshot, refuses the write before anything is sent.
        if (why := self._unconfirmed()) is not None:
            # Reads keep serving the installed snapshot through an outage; a write is decided only against one the
            # watcher confirms: its latest poll succeeded, within the bound (a poll that hangs only grows old).
            logger.warning("a write was refused before it was decided: %s", why)
            return WriteResult(approved=False, refusal=SnapshotUnavailable.MESSAGE, target=None)
        try:
            # The snapshot, the versions it was resolved with and the watcher that supplied them (None: this request's
            # own reload), selected together, as `_grants_for` orders it: the snapshot first, then the grants.
            if getattr(self.settings, "control_dsn", None):
                served, versions, supplier = self._selected()
            else:
                served, versions, supplier = self._reloaded(), None, None
        except SnapshotUnavailable:  # its reload logged why
            return WriteResult(approved=False, refusal=SnapshotUnavailable.MESSAGE, target=None)
        except SnapshotMissing as exc:
            logger.warning("a write was refused before it was sent: %s", _why(exc))
            return WriteResult(approved=False, refusal=SnapshotUnavailable.MESSAGE, target=None)
        if unpublished := _unpublished(versions):
            # Reads are served from a snapshot this replica holds in place of the published one; a write decided
            # against it could pass a check the published one would fail (its views, its column types).
            logger.warning("a write was refused before it was decided: %s",
                           "; ".join(f"{source}: {why}" for source, why in sorted(unpublished.items())))
            return WriteResult(approved=False, refusal=SnapshotUnavailable.MESSAGE, target=None)
        grants = self.authz.grants_for(identity)
        snapshot = self._served(grants, served)
        visible = visible_schema(snapshot, grants) if snapshot else {}
        policy = build_access_policy(snapshot, grants) if snapshot else AccessPolicy()
        dialect = getattr(self.adapter, "dialect", "duckdb")
        # The same map the read path builds in `plan_query`. Without it the write decider's view
        # floor is a parameter nobody passes -- the whole control, satisfied in tests and absent
        # in production.
        views = inventory_for(snapshot)
        verdict = decide_write(sql, visible, grants, adapter=self.adapter, dialect=dialect,
                               policy=policy, views=views,
                               # M226: a federated grant is keyed `catalog.table`, a single
                               # source's by the name alone, and only the registry says which.
                               registry=getattr(self.adapter, "registry", None),
                               # M3: the deployment switch reaches the decider, so a disabled
                               # deployment refuses in our vocabulary instead of letting the
                               # read-only attachment raise and calling that a refusal.
                               writes_enabled=writes_enabled,
                               types=column_types(snapshot) if snapshot else None)
        if not isinstance(verdict, ApprovedWrite):
            return WriteResult(approved=False, refusal=verdict.message, target=verdict.subject)
        # Checked again as it is sent: the decision can take a while (it may ask the source), and the watcher may have
        # stopped vouching for the snapshot meanwhile, or installed another, which this write was not decided against.
        if (why := self._unvouched(served, supplier)) is not None:
            logger.warning("an approved write was not sent: %s", why)
            return WriteResult(approved=False, refusal=SnapshotUnavailable.MESSAGE, target=None)
        # And once more inside the adapter, after its wait for a connection and its setup, right before the statement
        # (`before_send`): the wait can be long, and the watcher can stop vouching during it. Only a watched write
        # passes it; a runtime never watched calls its adapter as it always has.
        sending: dict = {}
        if supplier is not None:
            def vouched() -> None:
                if (why := self._unvouched(served, supplier)) is not None:
                    raise WriteNotVouched(why)

            sending["before_send"] = vouched
        # An adapter that takes a write's connections before sending it (a federation) is given the catalogs the write
        # reads and writes as it is sent.
        write = getattr(self.adapter, "execute_write", None)
        try:
            result = (write(verdict.target_sql, verdict.catalogs, **sending) if write is not None
                      else self.adapter.execute(verdict.target_sql, **sending))
        except WriteNotVouched as exc:
            logger.warning("an approved write was not sent, checked as it was about to be: %s", exc)
            return WriteResult(approved=False, refusal=SnapshotUnavailable.MESSAGE, target=None)
        except SourceStoppedAnswering:
            # The source stopped answering while the write ran, or a table it read was rewritten there: its transaction
            # was rolled back, so it is not the source's refusal; but it had been sent, so what it set off outside the
            # transaction may have happened.
            logger.warning("a write's source stopped answering, or a table it read was rewritten there, while it ran; "
                           "its transaction was rolled back")
            return WriteResult(approved=False, refusal=WRITE_NOT_APPLIED, target=verdict.target,
                               plan_sql=verdict.plan_sql, target_sql=verdict.target_sql, asked_sql=verdict.asked_sql,
                               narrowed=getattr(verdict, "narrowed", None))
        except NoConnectionInTime:
            # No connection to the source came free within the time a write may wait, or the one its setup opened was
            # refused, or other calls or a change on the source held it back that long: nothing of it ran, so it is not the
            # source's refusal, and the same write may be sent again.
            logger.warning("a write was not sent: no connection to the source in time, or something on it held it back")
            return WriteResult(approved=False, refusal=WRITE_NOT_SENT, target=verdict.target,
                               plan_sql=verdict.plan_sql, target_sql=verdict.target_sql, asked_sql=verdict.asked_sql,
                               narrowed=getattr(verdict, "narrowed", None))
        except StatementRefused as exc:
            # Refused by the adapter's own check, not by the source. Why is for the log, as the source's words are below.
            logger.warning("mnemiq refused a write before it was sent: %s", exc)
            return WriteResult(approved=False, refusal=WRITE_REFUSED_UNSENT, target=verdict.target,
                               plan_sql=verdict.plan_sql, target_sql=verdict.target_sql, asked_sql=verdict.asked_sql,
                               narrowed=getattr(verdict, "narrowed", None))
        except Exception as exc:  # the read-only attach backstop rejects the write here
            # The decision was evaluated even though the source refused the statement, so the
            # narrowing is a fact about this attempt and travels with it.
            #
            # `refusal` is returned to the MCP caller by `db_write`, so the source's own words
            # cannot ride in it -- the backstop this fires on is a permission or connection
            # error, which is precisely the kind that names what it refused. Same split the
            # read path makes: our sentence to the caller, the source's to the log.
            logger.warning("the source refused a write; it said: %s", exc)
            return WriteResult(approved=False, refusal="the source rejected the write",
                               target=verdict.target, plan_sql=verdict.plan_sql,
                               target_sql=verdict.target_sql, asked_sql=verdict.asked_sql,
                               narrowed=getattr(verdict, "narrowed", None))
        rows = (result[0][0] if result and len(result[0]) == 1
                and isinstance(result[0][0], int) else None)
        return WriteResult(approved=True, target=verdict.target, rows_affected=rows,
                           plan_sql=verdict.plan_sql, target_sql=verdict.target_sql,
                           asked_sql=verdict.asked_sql,
                           narrowed=getattr(verdict, "narrowed", None))


def _authz(settings: Settings) -> AuthzProvider:
    return FileAuthzProvider(settings.authz_path) if settings.authz_path else DenyAll()


def _binding_ended(answer: SessionAnswer | None, database_id: int) -> Exception:
    """What a request ends as when the extension's `session_binding` answers neither bound nor not (`answer`), each
    logged here: none of them says the person's session is or is not the snapshot's, so none refuses the person as not
    bound, and the person is held."""
    if answer is SessionAnswer.UNREAD:
        detail = f"Superset's mnemiq extension could not read the session for this person on database {database_id}"
        logger.warning("%s, so this request is not answered; the next one asks again", detail)
        return BindingUnread(detail)
    if answer is SessionAnswer.NOT_ORACLE:
        logger.warning("Superset database %s is not an Oracle database, and the snapshot was read from Oracle",
                       database_id)
        return SupersetMisconfigured(NOT_ORACLE)
    if answer is SessionAnswer.NOT_SHOWN:
        logger.warning("Superset does not show this person database %s", database_id)
        return SupersetDenied("Superset did not show this person the database Superset mode answers from",
                              detail=f"database {database_id} not found for this person")
    logger.warning("Superset's mnemiq extension gave session_binding an answer this mnemiq cannot read")
    return SupersetToolError(UNREADABLE)


def superset_source_refusal(snapshot: Snapshot, settings: Settings) -> str | None:
    """Why Superset mode will not serve `snapshot`, or None when it will.

    It serves only a snapshot enriched through Superset from the database and schema it is configured for, which its
    `superset:source` job records, or one enriched directly from Oracle for Superset mode from the schema it is
    configured for, which its `superset:oracle` job records (`mnemiq enrich --for-superset`); one of the two kinds, never
    both. A snapshot read any other way may hold sample values that Superset's row rules would keep from the person
    asking, and one read from another database or schema describes tables this deployment does not answer from."""
    jobs = [job for job in snapshot.jobs if job.id in SERVED_JOBS]
    if not jobs:
        return (f"the snapshot for source {snapshot.source_id!r} was not enriched through Superset, and Superset mode "
                "serves only one that was: a snapshot read over a direct connection may hold sample values Superset's "
                "row rules would keep from the person asking. Run `mnemiq enrich` in Superset mode, then `mnemiq build`"
                "; on Oracle, `mnemiq enrich --for-superset` over a direct connection, then `mnemiq build`")
    if len({job.id for job in jobs}) > 1:
        return (f"the snapshot for source {snapshot.source_id!r} records both an enrichment through Superset (its "
                f"{SUPERSET_SOURCE_JOB} job) and one directly from Oracle (its {SUPERSET_ORACLE_JOB} job), so the "
                "database it was read from cannot be told: run `mnemiq enrich` again")
    for job in jobs:
        if job.id == SUPERSET_ORACLE_JOB:
            if (refusal := _oracle_source_refusal(job, settings)) is not None:
                return refusal
            continue
        if job.status != "done":
            return (f"the snapshot's enrichment through Superset did not finish (its {SUPERSET_SOURCE_JOB} job is "
                    f"{job.status!r}): run `mnemiq enrich` again")
        source = _superset_source(job.detail)
        if source is None:
            return (f"the snapshot's record of the Superset database it was read from (its {SUPERSET_SOURCE_JOB} job) "
                    "cannot be read, so the snapshot is not served: run `mnemiq enrich` again")
        database_id, schema = source
        if database_id != settings.superset_database_id:
            return (f"the snapshot was enriched from Superset database {database_id}, and MNEMIQ_SUPERSET_DATABASE_ID is "
                    f"{settings.superset_database_id}: enrich this deployment's database, or set the id to the one it "
                    "was enriched from")
        if schema != settings.superset_schema:
            return (f"the snapshot was enriched from schema {schema!r}, and MNEMIQ_SUPERSET_SCHEMA is "
                    f"{settings.superset_schema!r}: enrich this deployment's schema, or set the schema to the one it "
                    "was enriched from")
    return None


def _oracle_source_refusal(job, settings: Settings) -> str | None:
    """Why Superset mode will not serve a snapshot for its `superset:oracle` job, or None.

    MNEMIQ_SUPERSET_SCHEMA names the schema as Superset shows it, and the job names it as Oracle stores it, so the two
    are compared through the one name mapping, in the direction Superset reads: the stored name Superset reads for the
    setting (`stored_name`), against the job's. Superset shows a schema stored `SHOP` and one stored `shop` alike, as
    `shop`, and reads `shop` as SHOP; compared the other way, a snapshot read from `shop` would be taken for SHOP's.
    The setting must also be the name Superset shows that schema by, the one its datasets record and its access check
    matches exactly: `SHOP` names the same stored schema as `shop`, but no dataset records it so, so it is refused,
    naming the spelling to set. The mapping is Oracle's, the job's dialect, whatever the process's reads: boot sets the
    dialect only once this check accepts the snapshot."""
    if job.status != "done":
        return (f"the snapshot's enrichment from Oracle for Superset mode did not finish (its {SUPERSET_ORACLE_JOB} job "
                f"is {job.status!r}): run `mnemiq enrich --for-superset` again")
    source = oracle_source(job.detail)
    if source is None:
        return (f"the snapshot's record of the Oracle database it was read from (its {SUPERSET_ORACLE_JOB} job) cannot "
                "be read, so the snapshot is not served: run `mnemiq enrich --for-superset` again")
    dialect = SERVED_JOBS[SUPERSET_ORACLE_JOB].dialect
    read = stored_name(settings.superset_schema, dialect=dialect)
    if (shown := superset_name(read, dialect=dialect)) != settings.superset_schema:
        return (f"MNEMIQ_SUPERSET_SCHEMA is {settings.superset_schema!r}, and Superset shows that schema, and records "
                f"it on its datasets, as {shown!r}: set MNEMIQ_SUPERSET_SCHEMA to {shown!r}")
    if read != source.schema:
        return (f"the snapshot was enriched from Oracle schema {source.schema!r}, and MNEMIQ_SUPERSET_SCHEMA is "
                f"{settings.superset_schema!r}, which Superset reads as {read!r}: enrich this deployment's schema, or "
                "set the schema to the one it was enriched from, as Superset shows it")
    return None


def superset_snapshot_dialect(snapshot: Snapshot) -> str:
    """Superset mode's SQL dialect for `snapshot`, one `superset_source_refusal` accepts: that of the database its job
    says it was read from. Raises ValueError for a snapshot that carries no such job."""
    dialects = {SERVED_JOBS[job.id].dialect for job in snapshot.jobs if job.id in SERVED_JOBS}
    if len(dialects) != 1:
        raise ValueError(f"the snapshot for source {snapshot.source_id!r} does not say which database it was read from")
    return dialects.pop()


def _superset_swap_refusal(snapshot: Snapshot, settings: Settings) -> str | None:
    """Why a server in Superset mode will not swap to `snapshot`, a newer one published, or None: the rule boot holds
    a snapshot to (`superset_source_refusal`), and the dialect, which boot set once from the snapshot it served and no
    swap changes. A snapshot read from another database is served by a server booted for it."""
    if (refusal := superset_source_refusal(snapshot, settings)) is not None:
        return refusal
    if (published := superset_snapshot_dialect(snapshot)) != (serving := superset_dialect()):
        return (f"the snapshot published for source {snapshot.source_id!r} was read from {published}, and this server "
                f"answers in {serving}'s SQL, set once as it booted: it keeps the snapshot it serves, answering nothing "
                "from it, until it is restarted to serve the new one")
    return None


def _superset_source(detail: str | None) -> tuple[int, str] | None:
    """The database id and schema a `superset:source` job's detail records, or None unless the detail is exactly what
    enrichment through Superset writes: those two, the backend `postgresql`, and `values` saying none were
    harvested."""
    try:
        record = json.loads(detail or "")
    except ValueError:
        return None
    if not isinstance(record, dict) or set(record) != _SUPERSET_SOURCE_FIELDS:
        return None
    database_id, schema = record["database_id"], record["schema"]
    # `type(...) is int`, since a JSON true reads as a bool, which Python also counts an int.
    if type(database_id) is not int or not isinstance(schema, str):
        return None
    if record["backend"] != SERVED_JOBS[SUPERSET_SOURCE_JOB].backend or record["values"] != "not harvested":
        return None
    return database_id, schema


def _warn_policy_advisories(authz: AuthzProvider, snapshot: Snapshot | None) -> None:
    """Say the two ways a policy silently grants less than its author meant, and one way it refuses:

    a row filter that fails to reach every table hanging off its tenancy axis, and a
    `pii_clearance`/`pii_mask` value that names no PII level and so clears nothing (M40).
    Both faithfully apply what the policy said, so nothing downstream complains. Advisory:
    it reports, it never refuses. The operator's policy is the operator's.

    The third is different in kind: a row-filter key that names no object in the snapshot makes
    the deciders refuse every read for that role (M50). It is reported here so the operator learns
    of it at boot rather than from a user.

    TWO CALL SITES, not one. `build_runtime` at boot, and `Runtime.reload_if_stale` on an
    actual version swap -- `warn_unfiltered_dependents` reads `snapshot.relationships`, so a
    swap bringing new dependent tables off a role's tenancy axis would otherwise be reported
    against the boot snapshot forever. See the cost note at the reload site: this is
    boot-shaped work and the swap puts it on a user request.
    """
    from mnemiq.authz.coverage import (
        warn_unfiltered_dependents,
        warn_unknown_filter_targets,
        warn_unknown_pii_levels,
    )
    from mnemiq.contract import IdentityContext

    roles = getattr(authz, "policy_roles", None)
    if roles is None:
        return  # a provider that cannot enumerate roles is not a provider with no holes
    for role in roles():
        grants = authz.grants_for(
            IdentityContext(tenant_id="boot", principal_id="boot", roles=[role])
        )
        # A clearance value outside the PII vocabulary is inert whatever the snapshot holds,
        # so it is warned about even when no snapshot is available to check filter coverage.
        warn_unknown_pii_levels(grants, role=role)
        if snapshot is not None:
            warn_unfiltered_dependents(grants, snapshot.relationships, role=role,
                                       views={v.object_id: v for v in snapshot.views})
            warn_unknown_filter_targets(grants, snapshot, role=role)


def _acknowledged(settings: Settings) -> frozenset[str]:
    """`MNEMIQ_ACK_ADVISORIES` parsed into `{advisory}:{verdict}` keys, lowercased."""
    raw = (settings.ack_advisories or "").strip()
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def _ack_did_not_apply(acknowledged: frozenset[str], matched: str | None,
                       prefix: str = "functions:") -> None:
    """Say, at INFO, that an acknowledgement key was set and silenced nothing.

    `prefix` selects the namespace: `functions:` for the inventory advisory, `views:` for the
    view one, `window:` for the prompt-window one. One helper for all, because the reasoning is
    identical and copies would drift.

    It says "did not apply" rather than "did not apply this boot". `_warn_source_enforcement`
    emits both phrasings, and the plain one is right here for a reason worth keeping: the view
    advisory re-runs on a snapshot swap, so this line can print mid-run, where naming the boot
    would name the wrong event.

    The sibling advisory stopped reporting on these keys because it cannot produce their
    verdicts -- correct, and it left them unmentioned by anyone, which is the same silence an
    unset key produces. A key that matched nothing has two readable causes and both are worth
    separating from "you did not set it": a verdict that did not occur this boot (the healthy
    case, a schema whose functions were removed), and a misspelled verdict half.
    """
    for entry in sorted(acknowledged):
        if not entry.startswith(prefix) or entry == matched:
            continue
        logger.info("MNEMIQ_ACK_ADVISORIES: %r did not apply -- either this source produced "
                    "no such verdict, or the verdict half is misspelled", entry)


def _warn_prompt_window(settings: Settings, con, snapshot, adapter, authz,
                        acknowledged: frozenset[str], profile: Profile | None = None) -> None:
    """Say at boot when the largest generation prompt cannot fit the server's window (M119).

    Without it the first sign is a question that retrieves the heaviest tables: vLLM refuses prompt
    plus reply budget past `--max-model-len`, and a server that cuts prompts has the answer refused
    by the cut check -- per question, after the work, and only for the questions that happen to
    reach the wide tables. What is measured and what is left out is in `mnemiq.llm.window`.

    TWO CALL SITES, like the view advisory and for the same reason: the cards are the subject, and a
    snapshot swap replaces them. A warning only: refusing to boot would stop the questions that fit.
    """
    try:
        # Inside the try, settings reads included: on a swap this runs on a user's ask, and an
        # advisory must never stop one any more than a boot.
        if not settings.llm_window_check or not settings.llm_base_url or snapshot is None:
            return
        from mnemiq.llm.window import worst_window

        # Per identity: what is sent to be counted must be what that identity's own questions
        # could send (`mnemiq.llm.window`).
        # Each form a mode sends, and the worst of them reported: `Settings.card_style` alone would pass a
        # deployment with one mode on a form that cannot fit, and no form is always the largest.
        # Only what this profile's own callers could send: the count sends the prompt to its endpoint, which may be hosted.
        restricted = ({"allowed": lambda identity: may_pick(profile, identity)}
                      if profile is not None and profile.roles is not None else {})
        reports = [worst_window(con, snapshot, settings.model_copy(update={"card_style": style}),
                                getattr(adapter, "dialect", "duckdb"), authz, **restricted)
                   for style in card_styles(settings)]
        report = max((r for r in reports if r is not None), key=lambda r: r.needed, default=None)
    except Exception as exc:  # noqa: BLE001 -- an advisory check must never stop a boot
        # INFO, not DEBUG: a server that cannot be reached is already a count it did not give, so
        # what lands here is the measurement itself failing (or a base URL httpx cannot parse),
        # and silence would read as "fits".
        logger.info("prompt window not checked: the measurement failed (%s)", exc)
        return
    if report is None:
        logger.info("prompt window not checked: neither a role in the access policy nor the "
                    "configured identity sees a table (no policy, one granting nothing, or one "
                    "that could not be read)")
        _ack_did_not_apply(acknowledged, None, prefix="window:")
        return
    if report.fits is None:
        logger.info("prompt window not checked: %s; set MNEMIQ_LLM_CONTEXT_WINDOW to check it",
                    report.sentence())
        _ack_did_not_apply(acknowledged, None, prefix="window:")
        return
    if report.fits:
        logger.info("prompt window fits: %s", report.sentence())
        _ack_did_not_apply(acknowledged, None, prefix="window:")
        return
    if report.floor_fits:
        # Answered, with fewer descriptions than enrichment wrote: the fit (M127) withholds the
        # ones the question is least about. Worth knowing, not a failure.
        verdict = "window:trims"
        log = logger.info if verdict in acknowledged else logger.warning
        log("prompt window fits only by withholding column descriptions: %s. With none, the "
            "longest prompt (%s) is %s tokens, so a question that retrieves those tables is sent "
            "with as many descriptions as fit, the ones it names first. Raise the window (vLLM "
            "--max-model-len) to send them all.", report.sentence(), f"for {report.floor_who}",
            f"{report.floor_tokens:,}")
        _ack_did_not_apply(acknowledged, verdict, prefix="window:")
        return
    verdict = "window:too-small"
    log = logger.info if verdict in acknowledged else logger.warning
    # CAN only on a real packet the server counted past the window; the upper bound alone, or an
    # estimate, is a risk to weigh -- raising capacity or cutting retrieval for a bound that
    # duplicated shared definitions would cost the operator for nothing.
    log("prompt window %s: %s. A question that retrieves those tables %s fail (vLLM refuses the "
        "request) or have its answer refused (a server that cuts the prompt). Raise the window "
        "(vLLM --max-model-len, Ollama OLLAMA_CONTEXT_LENGTH) up to the model's own limit; past it, "
        "send less -- fewer tables a question (MNEMIQ_RETRIEVAL_K) when many fill the prompt, or "
        "fewer in the source manifest's `tables` list: even without column descriptions, which "
        "mnemiq withholds to fit, those tables do not fit.",
        "TOO SMALL" if report.certain else "MAY BE TOO SMALL", report.sentence(),
        "can" if report.certain else "may")
    _ack_did_not_apply(acknowledged, verdict, prefix="window:")


def _warn_cut_meaning(snapshot: Snapshot | None) -> None:
    """Say, at load, each piece of certified meaning the prompt shows only in part (`cut_meaning`).

    At boot and on a snapshot swap, beside the view advisory, because the snapshot is its subject. Not acknowledgeable:
    the operator's remedy is to shorten the text, and until then every answer that uses it reads a text cut short."""
    if snapshot is None:
        return
    for sentence in cut_meaning(snapshot):
        logger.warning("%s. Shorten it, or split it in two", sentence)


def _warn_unjoined_lookups(snapshot: Snapshot | None) -> None:
    """Say, at load, each table whose lookup-grounded code list has no join the snapshot records (`unjoined_lookups`).
    Direct mode withholds such a table whole from every identity whose grants filter any table's rows, since the list
    cannot say whose labels it carries (`filtered_scoped`); without this line it would go unsaid.

    At boot and on a snapshot swap, beside the policy advisories, in direct mode alone: Superset mode reads its snapshot
    by its own rule. One line per snapshot loaded, naming the tables, never a value. Not acknowledgeable: enriching the
    source again records the join, or leaves no such list. A snapshot that cannot be read for it is said and skipped:
    an advisory never stops a boot, or a swap on a user's request."""
    if snapshot is None:
        return
    try:
        tables = unjoined_lookups(snapshot)
    except Exception as exc:  # the snapshot unreadable for it: report and go on
        logger.warning("lookup-grounded code lists were not checked for a recorded join (%s: %s)",
                       type(exc).__name__, exc)
        return
    if tables:
        logger.warning("%s: a code list grounded from a lookup table whose join this snapshot records nowhere, so it "
                       "cannot say whose labels it carries. To every identity whose grants filter any table's rows, "
                       "each such table is shown nothing enrichment read from its rows. Enrich the source again to "
                       "record the join", ", ".join(tables))


def _row_filtered_tables(authz: AuthzProvider | None) -> set[str] | str:
    """Every table some role of the policy reads through a row filter, or why that cannot be said.

    From one read of the policy (`row_filtered_objects`), never from its roles and their grants read one by one: a
    policy edited between those reads could pair one version's roles with another's filters. A provider that cannot
    say, or a policy that cannot be read, is not one without row filters."""
    read = getattr(authz, "row_filtered_objects", None)
    if read is None:
        return "the access policy's row filters cannot be listed"
    tables = read()
    if tables is None:
        return "the access policy could not be read"
    return set(tables)


def _warn_stale_codes(snapshot: Snapshot | None, con, authz: AuthzProvider | None, *, superset: bool) -> None:
    """Say, at load, each definition that names codes its column holds none of (`stale_codes`).

    At boot and on a snapshot swap, beside the cut warning, because the snapshot's definitions are its subject. Not
    acknowledgeable: the writer follows the definition, so until it is corrected every question it governs filters on a
    value no row has.

    The real values are quoted as the value check quotes them (`shown`, the few most like the code), except for a table
    some role reads through a row filter, or under a policy that cannot be read or whose roles cannot be listed: the
    value index is read without any filter, so listing them would show values from rows a role cannot read (M5), and
    the line says why.

    Superset mode judges nothing (`NoValueIndex`): what it may read of a value index is decided per request, by the row
    rules of the person asking (`served_values`), and this line is no person's. An index that cannot be read is said
    and skipped: an advisory never stops a boot, or a swap on a user's request."""
    if snapshot is None:
        return
    try:
        # The served source's values alone: another source's in the same store never vouches for a code, nor is shown.
        found = stale_codes(snapshot, NoValueIndex() if superset else
                            ValueIndex(con, source_id=snapshot.source_id).at(snapshot.value_index_digest))
        filtered = _row_filtered_tables(authz) if found else set()
    except Exception as exc:  # the index, the store or the policy unreadable: report and go on
        logger.warning("definitions were not checked against the value index (%s: %s)", type(exc).__name__, exc)
        return
    from mnemiq.sql.qualify import names_one_object

    for stale in found:
        codes = ", ".join(repr(c) for c in stale.codes)
        if isinstance(filtered, str):
            held = (f"its values are not listed, because {filtered}, so a row filter may apply to it and the value "
                    "index is read without one")
        elif any(names_one_object(obj, filtered) for obj in stale.objects):
            held = "its values are not listed, because a row filter applies to it and the value index is read without one"
        else:
            held = f"its values include: {', '.join(shown(v) for v in stale.nearest)}"
        logger.warning("definition %r names %s for %s, which holds none of them; %s. A query that follows the "
                       "definition filters on a value no row has: correct the definition",
                       stale.term, codes, stale.column, held)


def _warn_view_inventory(snapshot, acknowledged: frozenset[str]) -> None:
    """The other two source-level reasons, which reached no reader either.

    `view-inventory-unavailable` and `view-inventory-never-asked` are suppressed from the
    per-answer sentence as source properties -- correctly, they hold for every answer -- so a
    boot line is the only reader left. A snapshot whose view discovery failed downgrades lineage
    on every statement reading a view.

    TWO CALL SITES. `build_runtime`, beside the function advisory and not inside it -- view
    discovery degrades independently, since `lineage_for` appends these codes without consulting
    the function inventory, and nesting this behind that advisory's returns ran it only for a
    source with no helpers at all, the one deployment shape that needs it least. And
    `Runtime.reload_if_stale`, on an actual version swap, because the snapshot is the subject
    and a hot swap is exactly when it changes.
    """
    # No `snapshot is None` guard on purpose. `inventory_for` already calls a missing snapshot
    # definitively VIEWS_UNAVAILABLE, so returning early here would suppress the one state it is
    # SURE about -- and a comment saying "this branch is wrong if you reach it" is a worse
    # guarantee than not having the branch.
    try:
        from mnemiq.sql.views import inventory_for

        views = inventory_for(snapshot)
    except Exception:  # noqa: BLE001 -- an advisory check must never stop a boot
        logger.debug("view-inventory advisory failed", exc_info=True)
        return
    if not getattr(views, "available", True):
        verdict = "views:unavailable"
        log = logger.info if verdict in acknowledged else logger.warning
        log("view inventory UNAVAILABLE: view discovery failed for this snapshot, so a "
            "statement reading a view cannot have its lineage confirmed and reports 'unknown'")
        _ack_did_not_apply(acknowledged, verdict, prefix="views:")
    elif not getattr(views, "asked", False):
        verdict = "views:never-asked"
        log = logger.info if verdict in acknowledged else logger.warning
        log("view inventory NEVER ASKED: this snapshot carries no view-discovery job, so a "
            "statement reading a view cannot have its lineage confirmed and reports 'unknown'")
        _ack_did_not_apply(acknowledged, verdict, prefix="views:")
    else:
        _ack_did_not_apply(acknowledged, None, prefix="views:")


def _warn_unconfirmable_functions(adapter, acknowledged: frozenset[str] = frozenset()) -> None:
    """Say, at boot, that this source can never confirm what a call is bound to.

    The fact is per-SOURCE, so it is said once. `calls_are_confirmable` is
    `licensed and not inventory.names`: a schema defining a single unrelated helper turns it
    false, and from then on every statement calling COUNT or SUM carries
    `unconfirmed-function-identity` and reports lineage `unknown`. Measured over three corpora
    -- BIRD/Spider 6% -> 92% of answers, the ACME demo 0% -> 88%, the live Oracle container
    92% on nine functions that are all test leftovers.

    Which is why this is a boot line and not a sentence on each answer. A caveat that fires on
    nine answers in ten is wallpaper, and `lineage_disclosure_sentence` stays silent on it for
    that reason; M35's deferral guard was withdrawn on exactly that failure at a lower rate.

    Three states, kept apart because they need different actions. A source that DEFINES
    functions is working as designed and the operator may want to know which. One that could
    not be ASKED is a capability gap in the adapter. One that was asked and FAILED is an
    outage. Advisory throughout: it reports, it never refuses.

    Acknowledgeable per verdict through `MNEMIQ_ACK_ADVISORIES`, like its sibling: the
    defines-helpers case is the NORMAL state of a healthy schema, so an operator who has read
    it once needs a way to stop reading it at every boot. Silencing is per verdict, so
    acknowledging a schema's helpers does not also silence an outage.
    """
    from mnemiq.sql.functions import inventory_from

    try:
        inventory = inventory_from(adapter)
    except Exception:  # noqa: BLE001 -- an advisory check must never stop a boot
        logger.debug("function-inventory advisory failed", exc_info=True)
        return
    if not inventory.available:
        # INFO rather than silence when acknowledged: the setting is defined as "log at
        # INFO instead of WARNING", and a verdict that vanishes is indistinguishable
        # from one that never occurred.
        verdict = "functions:unavailable"
        log = logger.info if verdict in acknowledged else logger.warning
        release = getattr(inventory, "unsupported_release", "")
        if release:
            # Not an outage: the source answered, and its release is older than the inventory's reads need.
            log(
                "source function inventory UNAVAILABLE: the source runs %s, and this engine needs "
                "PostgreSQL 14 or later to read what a statement runs on it, so every statement "
                "against it is refused until it does", release)
        else:
            log(
                "source function inventory UNAVAILABLE: the source was asked and could not answer, "
                "so no answer can confirm what a call is bound to and every one carrying a call "
                "will report lineage 'unknown'")
        _ack_did_not_apply(acknowledged, verdict)
        return
    if not inventory.asked:
        # INFO rather than silence when acknowledged: the setting is defined as "log at
        # INFO instead of WARNING", and a verdict that vanishes is indistinguishable
        # from one that never occurred.
        verdict = "functions:never-asked"
        log = logger.info if verdict in acknowledged else logger.warning
        log(
            "source function inventory NEVER ASKED: this adapter does not implement "
            "`user_functions`, so no answer can confirm what a call is bound to and every one "
            "carrying a call will report lineage 'unknown'")
        _ack_did_not_apply(acknowledged, verdict)
        return
    if not inventory.covers_view_bodies and not inventory.names:
        # The FOURTH function case, and it reached NO reader. A source that defines nothing
        # still cannot certify a VIEW BODY's calls when the licence does not cover them, so
        # `unconfirmed-function-identity` fires on every answer reading a view -- suppressed
        # from the per-answer sentence as source-level, and matched by none of the three
        # branches above. Silent everywhere while the marker said `unknown`, which is the
        # shape this split exists to avoid.
        verdict = "functions:no-view-bodies"
        log = logger.info if verdict in acknowledged else logger.warning
        log("source function inventory does not cover VIEW BODIES: this source defines no "
            "functions of its own, and calls inside a view body still cannot be confirmed, "
            "so an answer reading a view reports lineage 'unknown'")
        _ack_did_not_apply(acknowledged, verdict)
        return
    if inventory.names:
        # INFO rather than silence when acknowledged: the setting is defined as "log at
        # INFO instead of WARNING", and a verdict that vanishes is indistinguishable
        # from one that never occurred.
        verdict = "functions:defines"
        log = logger.info if verdict in acknowledged else logger.warning
        log(
            "source defines %d function(s), so this engine cannot tell a builtin from a "
            "same-named one: every answer carrying a call reports lineage 'unknown'. "
            "Names: %s", len(inventory.names), ", ".join(sorted(inventory.names)[:10]))
        _ack_did_not_apply(acknowledged, verdict)
        return
    _ack_did_not_apply(acknowledged, None)


# Advisories that live in their OWN function and still share this setting's namespace,
# so the validator inside `_warn_source_enforcement` does not call their keys unknown.
# Names only; each advisory owns its own verdicts.
_ACK_SIBLINGS = frozenset({"functions", "views"})


def _warn_source_enforcement(adapter, acknowledged: frozenset[str] = frozenset()) -> None:
    """Say, at boot, whether the SOURCE is actually enforcing row security -- when it can tell.

    `OracleAdapter.assert_enforcing` was written, tested against a live instance across four
    verdicts, and **called by nothing outside its own tests**. That is the shape **M26** is about:
    a seam wired at one end, with a green suite, reporting nothing in production. Found by an
    adversarial review of the lane that built it, not by the lane.

    **It warns; it does not refuse**, and that is a decision rather than caution. Under the
    2026-08-29 direction the ENGINE still enforces RLS/CLS -- delegation to the database is v2 --
    so a `bypassing` connection today is one where mnemiq's own filters are still in force and
    refusing to boot would take a working deployment down over a control that is not yet load
    bearing. **When delegation lands, this must become fail-closed**, which is exactly what
    **M57** is open for; the value of wiring it now is that the verdict is visible from the first
    Oracle deployment rather than from the one after the trust boundary moves.

    It reports on two questions, both optional and both skipped by an adapter that cannot answer:
    whether the SOURCE is enforcing row security, and whether `read_only` rests on this adapter's
    statement gate alone. The second exists because that gate provably cannot see a write reached
    through an `AUTONOMOUS_TRANSACTION` function, and a view can hide the call so the statement
    text names nothing -- so the reachable question is whether the connection could write at all.

    Any adapter that grows either method is picked up here without further wiring, which is the
    property whose absence produced the finding.
    """
    # The level tracks whether the operator can DO anything, and BOTH of this function's earlier
    # answers to that were wrong in opposite directions.
    #
    # It first warned on every verdict, so a correctly configured read-only deployment printed a
    # warning at every boot -- noise, and a review said so. I then demoted `assert_read_only`'s
    # `unverifiable` to INFO on the premise that "nothing further exists to do". **That premise is
    # false, and demoting it suppressed a real gap**: default logging is WARNING, so the operator
    # of exactly the deployment we recommend was told NOTHING, while a principal holding SELECT on
    # one view can still cause a write. Measured both ways.
    #
    # There IS an action, and it is the one the 2026-08-29 direction already names: stop treating
    # `read_only=True` as a guarantee and enforce read-only in the DATABASE. So the verdict warns,
    # and the message says that rather than describing a state. The cost is one line per process
    # start, which is the right price for "this safety property does not hold"; the earlier noise
    # complaint is answered by making the warning true and actionable, not by silencing it.
    # The QUIET set is what an operator can do nothing further about, not what sounds acceptable --
    # the same rule that demoted `unverifiable` to INFO. `constrained` belongs here for the
    # opposite reason to `writable`: it is the STRONGEST verdict this check produces, a database
    # open read-only that refuses every write from every principal. It was omitted when it was
    # added one commit earlier, so the single deployment that actually closes M66 was the one
    # warned at every boot -- the always-on warning that finding already spent five rounds removing,
    # recreated for the good case by adding the good case.
    # The one verdict an acknowledgement cannot silence (**M74**). Every other verdict describes
    # a gap an operator can assess and accept; this one says the database's own row security does
    # not apply to this principal at all. It is not currently load-bearing -- the engine still
    # enforces, so `bypassing` is latent -- and that is the argument FOR refusing the ack rather
    # than against it: an environment variable set today survives into the deployment where
    # enforcement moves to the database (**M57**), and would silence the control on the first day
    # it means anything.
    _UNACKNOWLEDGEABLE = {"source-enforcement:bypassing"}
    advisories = (("assert_enforcing", "source enforcement", {"attached"}),
                  ("assert_read_only", "read-only basis", {"writable", "constrained"}))
    # A typo'd acknowledgement silently does nothing and looks exactly like no acknowledgement --
    # the operator keeps getting the warning and has no way to tell which. Two different causes
    # share one observable, which is the collapse this codebase keeps closing, here in the
    # mechanism added to answer a review. The two halves are reported differently because only one
    # is definitely a mistake: an unknown ADVISORY name cannot be right, while an acknowledged
    # verdict that simply did not occur this boot is the normal case for a deployment whose state
    # improved, and warning about it would recreate the noise this setting exists to remove.
    # Every advisory this setting accepts, not just this function's. Built from the local
    # tuple alone, a key belonging to a SIBLING advisory reported as naming no advisory at
    # all -- sending the operator to hunt a typo they did not make, which is the
    # two-causes-one-observable collapse this very block exists to prevent.
    known = {label.replace(" ", "-").lower() for _, label, _ in advisories} | _ACK_SIBLINGS
    for entry in sorted(acknowledged):
        if entry.split(":", 1)[0] not in known:
            logger.warning("MNEMIQ_ACK_ADVISORIES: %r names no advisory; known: %s. "
                           "It acknowledges nothing", entry, ", ".join(sorted(known)))
    matched: set[str] = set()
    assessed: set[str] = set()

    for name, label, quiet in advisories:
        assess = getattr(adapter, name, None)
        if assess is None:
            continue  # this adapter cannot answer; only OracleAdapter implements either today
        try:
            verdict, detail = assess()
        except Exception as exc:  # a source that will not answer must not stop the engine booting
            logger.warning("could not assess %s: %s", label, exc)
            continue
        # Recorded only on SUCCESS. Set before the call, an advisory that RAISED counted as
        # assessed, so an unmatched ack for it was diagnosed "the verdict changed" while the real
        # cause -- the exception -- was logged two lines above it.
        assessed.add(label.replace(" ", "-").lower())
        # An operator who has assessed a gap and accepted it can acknowledge THAT VERDICT, by
        # `<advisory>:<verdict>` -- not the advisory as a whole. Acknowledging the advisory would
        # silence a WORSE verdict arriving later: `read-only basis` moving from `unverifiable`
        # (the unclosable ceiling) to `gate_only` (a principal that now holds write privilege) is
        # exactly the change worth paging on, and a coarser switch would hide the regression along
        # with the accepted state.
        key = f"{label.replace(' ', '-')}:{verdict}".lower()
        if verdict in quiet:
            logger.info("%s: %s -- %s", label, verdict, detail)
        elif key in _UNACKNOWLEDGEABLE:
            # Counted as MATCHED even though it silences nothing, and that is the careful part:
            # leaving it unmatched would send it to the diagnosis below, which would tell the
            # operator "the verdict changed" about a verdict that occurred and was refused a
            # silencer. Two different causes sharing one message is the collapse this function
            # already exists to avoid.
            matched.add(key)
            logger.warning("%s: %s -- %s", label, verdict, detail)
            if key in acknowledged:
                logger.warning(
                    "MNEMIQ_ACK_ADVISORIES: the entry %r was set and is REFUSED -- it is the one "
                    "entry that cannot silence its verdict, because that verdict says the "
                    "DATABASE enforces nothing for this connection. Today the "
                    "engine's own filters are still in force, so it is latent rather than live -- "
                    "which is exactly why acknowledging it is refused. An acknowledgement made "
                    "while it is latent would still be set on the day enforcement moves to the "
                    "database and it stops being latent", key)
        elif key in acknowledged:
            matched.add(key)
            logger.info("%s: %s (acknowledged via MNEMIQ_ACK_ADVISORIES) -- %s",
                        label, verdict, detail)
        else:
            logger.warning("%s: %s -- %s", label, verdict, detail)

    # Three reasons an acknowledgement goes unused, and the message names the right one. The third
    # is the one a review caught: only `OracleAdapter` implements either method, so an ack carried
    # from an Oracle deployment to a Postgres one is neither stale nor misspelled -- the check
    # never ran. Telling that operator "the verdict changed" sends them to look at a verdict that
    # was never produced.
    for entry in sorted(acknowledged - matched):
        advisory = entry.split(":", 1)[0]
        if advisory not in known:
            continue  # already warned about above, as an advisory that does not exist
        if advisory in _ACK_SIBLINGS:
            continue  # another function's advisory; only it can say whether the key applied
        if advisory not in assessed:
            logger.info("MNEMIQ_ACK_ADVISORIES: %r did not apply -- this source produced no "
                        "verdict for %r (not implemented here, or the assessment failed above), "
                        "so nothing was acknowledged", entry, advisory)
        else:
            logger.info("MNEMIQ_ACK_ADVISORIES: %r did not apply this boot -- either the verdict "
                        "changed, or the verdict half is misspelled", entry)


def _resolve_verify_level(mode_verify: str, override: str | None) -> str:
    """Apply the MNEMIQ_VERIFY override to a mode's default verify level.
    "0" forces off (byte-for-byte escape hatch); "1" forces full; unset keeps the mode default."""
    if override == "0":
        return "off"
    if override == "1":
        return "full"
    return mode_verify


def _build_verifier(level: str, *, threshold: float, grounding: bool, judge, fail_closed: bool,
                    sanity: bool = True):
    """None when off; else a Verifier with sanity on unless the deployment turned it off
    (`MNEMIQ_VERIFY_SANITY=0`), and the judge only at 'full'.

    `fail_closed` is passed to every level even though only 'full' can reach an unavailable
    judge. Passing it conditionally would make the mode table decide a deployment's policy, and
    a mode promoted to 'full' later would silently arrive at the wrong one.

    `sanity` was hard-coded True here while the eval door read the setting, so the setting did
    nothing for a deployment and an eval run with it off measured a product nobody could run.
    Wired rather than relabelled "eval path": every other verifier switch but the judge's reaches
    both doors, and with an empty result answered when its values are grounded (M146), turning
    the layer off is what a deployment does to answer every empty and null result, the judge
    kept -- a decision worth making on purpose, and one the default does not make.
    """
    if level == "off":
        return None
    judge = judge if level == "full" else None
    if not sanity and not grounding and judge is None:
        # No layer would run, and a verifier that runs none stamps every answer `pass`, which the
        # wire calls `verified: "basic"`, the deterministic net: no verifier, so no stamp (the task
        # review of ui-36).
        return None
    return Verifier(threshold=threshold, sanity=sanity, grounding=grounding, judge=judge,
                    fail_closed=fail_closed)


def _build_metric_step(settings: Settings, *, client) -> LLMMetricStep:
    """The metric step on `client`, the writer's, or on a client of its own where a metric endpoint, model or key is
    set (`metric_endpoint`), as the judge's is built."""
    if settings.metric_base_url or settings.metric_model or settings.metric_api_key:
        base, key = settings.metric_endpoint()
        client = LLMClient(settings.model_copy(update={
            "llm_base_url": base, "llm_api_key": key, "llm_model": settings.metric_model or settings.llm_model}))
    return LLMMetricStep(client)


def _build_mode_verifiers(settings: Settings, *, client, modes: dict[str, Mode] | None = None):
    """Return ({mode_name: Verifier|None}, judge_build_count). The judge is built at most once
    (self-judge on the local model, unless MNEMIQ_VERIFY_* points elsewhere) and shared across
    every mode that needs it."""
    override = settings.verify_override
    modes = modes if modes is not None else modes_for(settings)
    levels = {name: _resolve_verify_level(m.verify, override) for name, m in modes.items()}
    judge = None
    judge_calls = 0
    if any(lvl == "full" for lvl in levels.values()):
        base, key = settings.verify_endpoint()
        if settings.verify_base_url or settings.verify_model or settings.verify_api_key:
            judge_client = LLMClient(settings.model_copy(update={
                "llm_base_url": base, "llm_api_key": key,
                "llm_model": settings.verify_model or settings.llm_model}))
        else:
            judge_client = client  # self-judge: reuse the generation client
        judge = SemanticJudge(judge_client)
        judge_calls = 1
    verifiers = {
        name: _build_verifier(levels[name], threshold=settings.verify_threshold,
                              grounding=settings.verify_grounding, judge=judge,
                              fail_closed=settings.verify_fail_closed,
                              sanity=settings.verify_sanity)
        for name in modes
    }
    return verifiers, judge_calls


def load_current_snapshot(settings: Settings, con) -> tuple[Snapshot, dict[str, str]]:
    """Resolve the current version per source (shared pointer when a control DSN is set, else
    local) and load the snapshot -- merged across sources when federated. Read on a store cursor of
    its own (`store_cursor`): a request's reload reads it from a worker thread, and requests share
    the store's connection."""
    with store_cursor(con) as store:
        return _current_snapshot(settings, store)


class ResolvedVersions(dict):
    """The version served per source, as a plain dict compares; `withheld`: each source whose metrics the snapshot
    served leaves out, with why (`_metrics_withheld`); and `unpublished`: each source this replica serves a version of
    other than the one the shared pointer publishes (it does not hold that one, or none is published), with why. Reads
    are served from such a snapshot; no write is decided against one. A swap reads them apart (`reload_if_stale`)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.withheld: dict[str, str] = {}
        self.unpublished: dict[str, str] = {}
        self.made_from: dict[str, list[Place]] = {}  # which database each source's snapshot says it was made from


def _unpublished(versions) -> dict[str, str]:
    """`versions.unpublished`, or none for versions resolved some other way."""
    return getattr(versions, "unpublished", {})


def _withheld(versions) -> dict[str, str]:
    """`versions.withheld`, or none for versions resolved some other way."""
    return getattr(versions, "withheld", {})


def _metrics_withheld(settings: Settings, snapshot: Snapshot, served: str, published: str | None) -> str | None:
    """Why a replica serves `snapshot` without its metrics, or None to serve them.

    Only under a shared pointer: a running replica swaps snapshots only when the version moves, so it serves metrics
    only from the snapshot `published` names, once published and held, and only from one whose version covers them
    (`version_scheme`; a snapshot keyed earlier may hold metrics the published row of that key does not). Decided
    whether or not `snapshot` holds any: a row replaced under its version by one without them is swapped in like any
    other, never left serving the metrics it dropped. Without a control database nothing swaps under a running server
    and its own store is the only one."""
    if not settings.control_dsn:
        return None
    if published is None:
        return "no snapshot is published for it yet; `mnemiq build` publishes one"
    if published != served:
        return f"the published snapshot {published} has not reached this replica's store, which serves {served}"
    if snapshot.version_scheme < VERSION_SCHEME:
        return (f"its snapshot {served} was keyed before metrics joined the version; `mnemiq enrich`, then "
                "`mnemiq build`, publishes one keyed anew")
    return None


def _vouched(settings: Settings, source_id: str, snapshot: Snapshot, served: str, published: str | None,
             versions: ResolvedVersions) -> Snapshot:
    """`snapshot`, as this replica may serve it: without its metrics when `_metrics_withheld` says why, noted in
    `versions.withheld`. A request reads its snapshot once, so the step, the writer's prompt and the verifier read
    the same."""
    if settings.control_dsn and published != served:
        versions.unpublished[source_id] = (
            "no snapshot is published for it" if published is None
            else f"the published snapshot {published} has not reached this replica, which serves {served}")
    if (why := _metrics_withheld(settings, snapshot, served, published)) is None:
        return snapshot
    versions.withheld[source_id] = why
    return snapshot.model_copy(update={"metrics": []})


def _say_withheld(now: dict[str, str], before: dict[str, str]) -> None:
    """Once per change: each source whose metrics are newly withheld, or withheld for a new reason, and each served
    again."""
    for source_id, why in sorted(now.items()):
        if before.get(source_id) != why:
            logger.warning("Metrics withheld for source %r: %s. Questions are answered without them until it "
                           "serves the published snapshot, keyed by a version that covers them.", source_id, why)
    for source_id in sorted(set(before) - set(now)):
        logger.info("Metrics served again for source %r.", source_id)


def _schema_path(loc: tuple) -> str:
    """A validation error's location as the schema names it: the model fields along it (`columns.unique_within`),
    list positions dropped, and stopping at the first part that is not a field of the model it reaches. A mapping's key
    (`unique_within` is keyed by observed values) is data, never logged."""
    parts: list[str] = []
    model: type[BaseModel] | None = Snapshot
    for part in loc:
        if isinstance(part, int):
            continue  # a position in a list
        if model is None or not isinstance(part, str) or part not in model.model_fields:
            break
        parts.append(part)
        annotation = model.model_fields[part].annotation
        found = [annotation, *typing.get_args(annotation)]
        found += [inner for each in list(found) for inner in typing.get_args(each)]
        model = next((t for t in found if isinstance(t, type) and issubclass(t, BaseModel)), None)
    return ".".join(parts) or "the document"


def _load(con, version: str, source_id: str) -> Snapshot:
    """`load_snapshot`, where a row `resolve` saw may be gone by the time it is read (another writer replaced it): a
    snapshot gone from the store, as `SnapshotMissing` says one is; or held in a shape this engine cannot read, which
    is no snapshot to serve either (`SnapshotUnavailable`)."""
    try:
        return load_snapshot(con, version)
    except KeyError:
        raise SnapshotMissing(f"the snapshot {version!r} for source {source_id!r} left the store as it was read") from None
    except ValidationError as exc:
        # A row this engine cannot read (a document of another engine's shape): no snapshot to serve. Its version and
        # the fields that failed are the reason, never the document's values.
        fields = sorted({_schema_path(error["loc"]) for error in exc.errors()})
        raise SnapshotUnavailable(f"the snapshot {version!r} for source {source_id!r} cannot be read by this engine "
                                  f"(fields: {', '.join(fields)})") from None


def _current_snapshot(settings: Settings, con) -> tuple[Snapshot, dict[str, str]]:
    specs = settings.source_specs()
    versions = ResolvedVersions()
    if len(specs) > 1:
        from mnemiq.semantic.federation import merge_snapshots

        pairs = []
        for spec in specs:
            v, published = resolve(con, settings.control_dsn, spec.id)
            if v is None:
                raise SnapshotMissing(
                    f"no snapshot for source {spec.id!r} -- run `mnemiq enrich` then "
                    "`mnemiq build` first"
                )
            versions[spec.id] = v
            snap = _load(con, v, spec.id)
            versions.made_from[spec.id] = snap.made_from
            pairs.append((spec, _vouched(settings, spec.id, snap, v, published, versions)))
        return merge_snapshots(pairs), versions
    # specs[0].id, not settings.source_id. Every multi-source branch above already keys on
    # spec.id; the single-source ones keyed on settings.source_id, which defaults to "acme" and is
    # never reconciled with a manifest's id. `enrich` writes the snapshot under the spec's id, so
    # a one-entry manifest naming anything else stored a snapshot that build, refresh and ask then
    # looked for under "acme" and never found -- "run `mnemiq enrich` first", forever, after a
    # successful enrich. Without a manifest the two are the same value, so this is a no-op there.
    sid = specs[0].id
    v, published = resolve(con, settings.control_dsn, sid)
    if v is None:
        raise SnapshotMissing(
            f"no snapshot for source {sid!r} in {settings.store_path!r} -- "
            "run `mnemiq enrich` then `mnemiq build` first"
        )
    versions[sid] = v
    snap = _load(con, v, sid)
    versions.made_from[sid] = snap.made_from
    return _vouched(settings, sid, snap, v, published, versions), versions


def _elsewhere(settings: Settings, versions, places: dict[str, Place], serving: dict[str, str] | None = None) -> dict[str, str]:
    """Each source whose snapshot, of those resolved as `versions`, was made from another database than its own, with why.
    `places` is where each source was reached (`place.connected`). One of the version `serving` holds was held to that as it was
    installed, and is not doubted for a link that leads elsewhere since: the connection does not."""
    made_from = getattr(versions, "made_from", {})  # none for versions resolved some other way
    if not any(made_from.values()):
        return {}
    return {spec.id: why for spec in settings.source_specs() if versions.get(spec.id) != (serving or {}).get(spec.id, "")
            and (why := place.elsewhere(settings, spec, made_from.get(spec.id, []), places.get(spec.id))) is not None}


def _refuse_elsewhere(settings: Settings, versions, places: dict[str, Place]) -> None:
    if stray := _elsewhere(settings, versions, places):
        raise SnapshotElsewhere("; and ".join(stray.values()))


def source_adapter(settings: Settings, *, read_only: bool):
    """The adapter a runtime runs its statements through, for the sources `settings` names, and
    the one anything grading against those sources runs on, so the two cannot differ.
    `read_only` attaches every source read-only. Refused in Superset mode, before a manifest is read or a federated
    store is built, since that mode opens no source connection of its own."""
    from mnemiq.superset.settings import refuse_a_direct_source

    refuse_a_direct_source(settings)
    specs = settings.source_specs()
    if len(specs) > 1:
        # Federated: ATTACH all sources into one DuckDB; the snapshot is the qualified union,
        # carrying the catalog->schema registry the decider expands with.
        from mnemiq.adapters.federated import FederatedAdapter

        from mnemiq.adapters.duckdb import UnparseableDSN

        try:
            return FederatedAdapter(specs, read_only=read_only, local_only=settings.local_only,
                                    statement_timeout_s=DEFAULT_TIMEOUT_S, pg_pool_max=settings.pg_pool_max)
        except UnparseableDSN as exc:  # a sentence, as the single-source door gives
            raise SnapshotMissing(str(exc)) from exc
    # Single source: dispatch on the SPEC, not on pg_dsn. This branch used to read
    # `settings.pg_dsn` directly, which meant a one-entry manifest was resolved into a spec
    # and then thrown away -- two sources were honoured and one was not. `adapter_for` is
    # shared with the enrich and refresh commands so the three doors cannot drift apart.
    from mnemiq.adapters.resolve import SourceUnconfigured, UnknownSourceKind, adapter_for

    try:
        # Bounded server-side at the execution timeout (M152): DuckDB's interrupt alone left
        # the request waiting on, and the database running, every query it gave up on.
        return adapter_for(specs[0], settings, read_only=read_only,
                           statement_timeout_s=DEFAULT_TIMEOUT_S)
    except (SourceUnconfigured, UnknownSourceKind) as exc:
        # Preserves the established contract: a source the engine cannot connect to raises
        # SnapshotMissing, now with a message that names what is actually missing. The
        # unknown-kind case is translated too because `mnemiq ask` and `mnemiq write` catch
        # SnapshotMissing and print it -- a typo in a manifest should be a sentence, not a
        # traceback, on every door.
        raise SnapshotMissing(str(exc)) from exc


def build_runtime(settings: Settings) -> Runtime:
    """The runtime for `settings`. A build that fails closes what it opened before the failure reaches the caller: a
    store left open keeps its file locked against the `mnemiq enrich` or `mnemiq build` that would repair it, however
    long a server holds on to the failure."""
    opened: list = []
    try:
        return _build_runtime(settings, opened)
    except BaseException:
        for resource in reversed(opened):
            try:
                resource.close()
            except Exception:
                logger.warning("closing %s after a failed runtime build failed too", type(resource).__name__,
                               exc_info=True)
        raise


def _build_runtime(settings: Settings, opened: list) -> Runtime:
    # The sources read once, before the adapter is built from them: every reload reads this same list.
    settings = settings.pin_sources()
    default_mode = settings.default_mode or DEFAULT_MODE
    if default_mode not in MODES:
        raise UnknownMode(
            f"MNEMIQ_MODE={default_mode!r} names no mode; valid modes: {sorted(MODES)}"
        )
    if settings.local_only:
        # Every extension the store and this reading's sources load, loaded before anything opens: a missing or
        # unloadable one is the typed `ExtensionsNotReady` here, where a server retries the build, rather than DuckDB's
        # own error mid-build. `serve`'s startup check leaves them to this, its build.
        from mnemiq import duckdb_extensions

        # Superset mode opens no source of its own, so it loads no scanner: its statements run through Superset.
        kinds = [] if settings.superset_mode else sorted({spec.kind for spec in settings.source_specs()})
        duckdb_extensions.check_extensions(
            [*duckdb_extensions.STORE_EXTENSIONS,
             *(duckdb_extensions.SOURCE_EXTENSIONS[k] for k in kinds if k in duckdb_extensions.SOURCE_EXTENSIONS)])
    # Decided before the store is read: Superset mode serves only a snapshot enriched through Superset, opens no source
    # connection of its own, keeps no result cache and offers no `deep`. Each request runs its statements through an
    # adapter built for it from the token it carries (`Runtime.ask`).
    superset = settings.superset_mode
    offered = frozenset(MODES) - _NOT_OFFERED_IN_SUPERSET_MODE if superset else None
    if offered is not None and default_mode not in offered:
        raise UnknownMode(f"MNEMIQ_MODE={default_mode!r} is not offered in Superset mode; valid modes: "
                          f"{sorted(offered)}")
    try:
        # Before anything opens. A sentence, as a mistyped source manifest is, on every door.
        profiles, default_profile = load_profiles(settings)
    except ProfileFileError as exc:
        raise SnapshotMissing(str(exc)) from exc
    con = init_store(settings.store_path, local_only=settings.local_only)
    opened.append(con)
    # Current version per source (shared pointer when a control DSN is set, else local) + snapshot. The pointer is read
    # as of `read_at`, which a watcher's age bound counts from, however long the boot after it takes.
    read_at = time.monotonic()
    snapshot, loaded_versions = load_current_snapshot(settings, con)
    _refuse_elsewhere(settings, loaded_versions, {})  # by what is written, before anything connects
    _say_withheld(_withheld(loaded_versions), {})
    places: dict[str, Place] = {}
    if superset:
        if (refusal := superset_source_refusal(snapshot, settings)) is not None:
            raise SnapshotMissing(refusal)
        # Superset mode's SQL dialect, set here once, before anything reads it: that of the database the snapshot was
        # read from, PostgreSQL's for a snapshot enriched through Superset and Oracle's for one enriched directly from
        # Oracle. A process that already set the other refuses (`use_superset_dialect`).
        use_superset_dialect(superset_snapshot_dialect(snapshot))
        # Runs nothing: `source_adapter` would refuse in this mode, and each request brings its own adapter.
        adapter = NoSourceConnection(superset_dialect())
    else:
        # Read-only attach unless writes are explicitly enabled -- the backstop under db_write.
        adapter = source_adapter(settings, read_only=not settings.write_enabled)
        if callable(getattr(adapter, "close", None)):
            opened.append(adapter)
        places = place.connected(adapter, settings.source_specs(), settings)
        _refuse_elsewhere(settings, loaded_versions, places)
        for source_id in sorted(sid for sid, made in getattr(loaded_versions, "made_from", {}).items() if not made):
            logger.warning("The snapshot of source %r does not say which database it was made from, so whether it is this one is "
                           "not checked. `mnemiq enrich` makes one that says.", source_id)

    # Live L2 (cross-replica) + observability sink when a control Postgres is configured;
    # L1-only + no-op sink otherwise (today, byte-for-byte). Superset mode keeps no result cache:
    # Superset applies its row rules to each person's statements, and the grants mnemiq reads from
    # it name tables, not those rules, so a result kept here could reach a person whose rules
    # differ. Superset's own result cache checks the person's access before it answers.
    if settings.control_dsn:
        from mnemiq.cache.postgres import PostgresCache
        from mnemiq.observability.metrics import PostgresSink

        # Each connection's owner is kept for closing the moment it exists: a later step of the build that fails
        # closes them (`build_runtime`).
        if superset:
            cache = NullCache()
        else:
            shared = PostgresCache(settings.control_dsn)
            opened.append(shared)
            cache = TwoTierCache(L1Cache(), shared)
        sink = PostgresSink(settings.control_dsn)
        opened.append(sink)
    else:
        from mnemiq.observability.metrics import NullSink

        cache = NullCache() if superset else TwoTierCache(L1Cache())
        sink = NullSink()
    # M26: the emitter shipped with NO CALLER. `Runtime.trace_sink` existed, the sink existed, its
    # tests passed, and nothing here ever constructed one -- so every answer in production emitted
    # nothing while a full suite stayed green. That is the seventh instance in two days of a seam
    # wired at one end, committed in the slice that was about that species. It is also why this
    # branch exists rather than a docstring saying the emitter is "available".
    trace_sink = None
    if settings.verity_traces_url:
        from mnemiq.observability.trace_sink import VerityTraceSink

        trace_sink = VerityTraceSink(settings)
    # Built at enrich time and persisted, exactly like the value index -- so ask-time needs the
    # store, not the records file. An unindexed store simply resolves nothing.
    ontology = OntologyIndex(con)
    # One set of components per profile, built once; each mode is a thin Agent over the same instances, and every
    # profile shares the source, the store, the cache and the grants.
    dialect = getattr(adapter, "dialect", "duckdb")
    loaded: dict[str, LoadedProfile] = {}
    for profile_name, profile in profiles.items():
        kit = build_components(profile.settings, adapter, con, source_id=snapshot.source_id)
        if superset:
            # Superset mode serves no value index from its agents, whatever the store holds: a direct
            # enrichment's values may be there, under this source id or another, and `ValueIndex`
            # unscoped reads every row of the table. Each request is handed the index it may read
            # (`served_values`): a harvested snapshot's own source's values of the tables whose values
            # its grants show, and none otherwise.
            kit = replace(kit, values=NoValueIndex())
        # Per-mode result verifier: sanity (free) in every mode, judge in `thinking` and `deep`; the
        # judge is built once and shared. MNEMIQ_VERIFY=0 forces off (byte-for-byte), =1 forces full.
        modes = modes_for(profile.settings)
        if offered is not None:
            modes = {name: mode for name, mode in modes.items() if name in offered}
        verifiers, _ = _build_mode_verifiers(profile.settings, client=kit.client, modes=modes)
        # One judge at most, shared by every mode that runs it; a self-judge calls the writer's client.
        judge = next((v.judge for v in verifiers.values() if v is not None and v.judge is not None), None)
        clients = (kit.client,) if judge is None or judge.client is kit.client else (kit.client, judge.client)
        # The metric step, on the writer's client or one of its own; counted with the others where a mode runs it.
        metric_step = _build_metric_step(profile.settings, client=kit.client)
        if any(mode.metric_step for mode in modes.values()) and metric_step.client is not kit.client:
            clients = (*clients, metric_step.client)
        agents = {
            name: build_agent(
                mode,
                generator=kit.generator,
                synthesizer=kit.synthesizer,
                adapter=adapter,
                cache=cache,
                corrector=kit.corrector,
                values=kit.values,
                selector=kit.selector,
                verifier=verifiers[name],
                guard_undefined_terms=profile.settings.guard_undefined_terms,
                guard_fanout=profile.settings.guard_fanout,
                max_question_chars=settings.max_question_chars,
                # On the profile's writer client; `build_agent` keeps it only where the mode turns the step on.
                metric_step=metric_step,
            )
            for name, mode in modes.items()
        }
        loaded[profile_name] = LoadedProfile(profile, profile_version(profile.settings, dialect), profile.settings, modes,
                                             agents, kit.fitter, clients, planner=kit.planner,
                                             interpreter=kit.interpreter, intent=kit.intent)
    default = loaded[default_profile]
    commit = read_engine_commit(settings.engine_commit)
    answer_log = build_answer_log(settings)
    if answer_log is not None:
        for profile_name, entry in loaded.items():
            answer_log.record_profile(profile_name, entry.version, resolved_view(entry.settings, dialect), commit)
    # Superset mode reads no policy file: Superset's roles and row rules decide what each person may read, and each
    # request is answered under the grants Superset gives it (`FixedGrants`). A policy file there would govern nothing,
    # so startup refuses one (`check_superset_settings`), and a runtime built past that holds none, advises on none
    # and measures none of its roles in the prompt window check.
    _boot_authz = DenyAll() if superset else _authz(settings)
    if not superset:
        _warn_policy_advisories(_boot_authz, snapshot)
        _warn_unjoined_lookups(snapshot)
    if superset:
        # `_warn_source_enforcement` and `_warn_unconfirmable_functions` read the source, which this runtime holds no
        # connection to.
        logger.info("Superset mode reads the function inventory per request, through Superset as the person "
                    "asking, so neither it nor the source's own enforcement is checked at boot")
    else:
        _warn_source_enforcement(adapter, _acknowledged(settings))
        _warn_unconfirmable_functions(adapter, _acknowledged(settings))
    # SIDE BY SIDE, not nested. View discovery degrades independently of the function
    # inventory -- `lineage_for` appends the view codes without consulting it -- so
    # calling this from inside the function advisory ran it only when that one found
    # nothing to report, which is every deployment except a schema with no helpers.
    _warn_view_inventory(snapshot, _acknowledged(settings))
    _warn_cut_meaning(snapshot)
    _warn_stale_codes(snapshot, con, _boot_authz, superset=superset)
    for profile_name, profile in profiles.items():
        if len(profiles) > 1:
            logger.info("the prompt window of profile %s:", profile_name)
        _warn_prompt_window(profile.settings, con, snapshot, adapter, _boot_authz, _acknowledged(settings), profile)
    runtime = Runtime(
        con=con,
        snapshot=snapshot,
        adapter=adapter,
        agent=default.agents[default_mode],
        embedder=LLMEmbedder(settings),
        authz=_boot_authz,
        settings=settings,
        agents=default.agents,
        modes=default.modes,
        router=StaticRouter(default=default_mode, offered=offered),
        loaded_versions=loaded_versions,
        places=places,
        sink=sink,
        trace_sink=trace_sink,
        ontology=ontology,
        fitter=default.fitter,
        profiles=loaded,
        default_profile=default_profile,
        answer_log=answer_log,
        engine_commit=commit,
        # Opened here, once, so no request writes to the store: a request reads it through `served_values`. Only on
        # Oracle, the one database a snapshot Superset mode serves may hold harvested values from.
        value_index=(ValueIndex(con, source_id=snapshot.source_id) if superset and superset_dialect() == "oracle"
                     else None),
    )
    runtime._confirmed(read_at)
    return runtime

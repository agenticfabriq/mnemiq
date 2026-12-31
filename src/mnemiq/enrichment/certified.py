from __future__ import annotations

import contextvars
import errno
import functools
import http.client
import json
import logging
import os
import re
import urllib.error
import urllib.request
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from pydantic import ValidationError

from mnemiq.config import CERTIFIED_RECORDS_PATH, shown_url_setting, verity_url_problem
from mnemiq.contract import PII_LEVELS, CertifiedRecord, CodedValue, Column, Job, Snapshot
from mnemiq.contract.records import PAYLOAD_ID_TYPES, PAYLOAD_TYPES, RecordIdsDiffer, ids_agree, shown_id
from mnemiq.contract.semantic import CertifiedRef, Relationship, known_pii_level
from mnemiq import verity_http
from mnemiq.enrichment.verity_auth import access_token
from mnemiq.ontology.records import ConceptScheme
from mnemiq.semantic.expr_columns import columns_read
from mnemiq.semantic.values import SENSITIVE_PII

logger = logging.getLogger(__name__)

# What an unrecognised `pii_level` is treated as (M41). `pii` over `phi` is a deliberate choice,
# not an ordering: both keep the column out of the value index, and claiming health data we were
# never told about would be a second wrong assertion on top of the one being corrected.
#
# Written as a literal and CHECKED, rather than derived. The first version read
# `sorted(SENSITIVE_PII)[0]`, which looks defensive and is not: it selects by spelling, so it
# happened to give "pii" only because of the alphabet, would pick wrongly if a third level were
# added, and raises IndexError on an empty set. A guard whose correctness is a coincidence of
# sort order is the shape this register keeps finding. The check below fails at import if the
# constant ever falls out of either set it has to belong to.
_MOST_SENSITIVE = "pii"
if _MOST_SENSITIVE not in SENSITIVE_PII or _MOST_SENSITIVE not in PII_LEVELS:
    raise RuntimeError(
        f"the fallback pii_level {_MOST_SENSITIVE!r} must be both a real level {PII_LEVELS} and "
        f"one the value-index gate treats as sensitive {sorted(SENSITIVE_PII)}"
    )

# object_type -> Snapshot list attribute, for standalone (non-column) records. An `example` is not one of them: its SQL is
# held to the check a question's own is before it is laid, by `feedback.lay.lay_certified`, once the snapshot is whole.
_STANDALONE = {
    "definition": "definitions",
    "metric": "metrics",
    "dimension": "dimensions",
    "relationship": "relationships",
    "table_facts": "table_facts",
}


# A record whose envelope will not yield an identity either. Named rather than dropped: a count
# with no name is worse than a name, and better than the silence this replaced.
_UNIDENTIFIED = "<unidentified record>"

# How much of a refusal body to read at all, for its refusal code (`_refusal_detail`).
_REFUSAL_BODY_BYTES = 4096

_MAX_PAGES = 10000  # a guard against a misbehaving server; real corpora are far smaller
_CACHE_VERSION = 1
# How stale a merged set may get before it is reconciled in full. A withdrawal is invisible to
# a delta, so this window is the only thing that ever removes one locally.
_DEFAULT_RESYNC_SECS = 86400


@dataclass(frozen=True)
class CertifiedSet:
    """The certified corpus, and whether we could READ it.

    `records` alone could not distinguish a tenant that has certified nothing from a Verity that
    refused us: both were `[]`. That is M2's defect a second time -- `GrantSet.available` exists
    because "the policy could not be read" and "the policy grants nothing" both denied everything
    and were the same empty set -- and here it is worse, because the failure looks like health. A
    deployment configured to answer from a certified corpus, whose pull 401s, answers UNGROUNDED
    and is indistinguishable from one that is working.

    NOT iterable and NOT truthy, deliberately. `if certified:` used to mean "non-empty"; on an
    object it would be silently True even for an unreadable corpus, which is this defect wearing a
    different hat -- so it raises rather than answering. Both refusals push every call site into
    saying `.records` or `.available` explicitly, which is the decision the type exists to force.

    `available` is True when we have a corpus to stand on, which includes two states that are not
    failures: nothing has been certified yet, and no `verity_records_url` is configured at all. It
    is also True when a failed pull degraded to a POPULATED cache, because last-known-good is an
    answer (M18); it is False only when we asked and came away with nothing to ground on.
    """

    records: list[CertifiedRecord]
    available: bool = True
    # What arrived and could NOT be read, by `<object_type>:<object_id>` off the envelope. A
    # record that fails validation is dropped so one bad row cannot sink the batch -- right, and
    # silent: the column it described then keeps the LLM's GUESSED `pii_level`, which
    # `build_access_policy` reads, so the loss quietly UN-MASKS a column and shrinks `_protected`
    # so the LLM may re-guess a meaning a human certified. Carried here so the run can say so
    # (M10); `available` is untouched, because part of a corpus is not none of it.
    skipped: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        raise TypeError(
            "CertifiedSet has no truth value: `if certified:` used to mean 'non-empty' and would "
            "now be True even for a corpus we could not read. Say `.records` for what we have or "
            "`.available` for whether we could read it."
        )


class CertifiedSetRefused(RuntimeError):
    """A certified set holding a record whose envelope and payload name different objects
    (`contract.records.RecordIdsDiffer`), refused whole.

    Not dropped as an unreadable record is: which object such a record certifies cannot be told,
    and every reading of it can leave a column less protected than the set certifies, or read an
    object as certified that is not. Laid by its payload, a column record would stand in the place
    of the payload column's own record; cached by its envelope, any such record would replace the
    envelope object's, a personal dimension's included, whose level its columns are read under; its
    reference would name what was not laid; dropped, it would leave the column it meant to the
    model's level, type and description. Refusing the set lays none of it, so nothing is left below
    what was certified, and the producer corrects the record. `records` holds each such record's
    `(object_type, envelope_id, payload_id)`; the message names them and nothing the records state.

    A set is refused, too, where it holds a version of a record that this engine cannot read and,
    under the same type and envelope id, a readable version is held, in the local record cache or
    earlier in the pull. Verity serves the version it certifies now, so the readable one is
    superseded: laid in the other's place, it would stand on an attestation that no longer holds,
    and could lower a column's level; dropped with it, it would leave the record's columns to the
    model. As for ids that differ, it is refused whatever is served after it under the same type and
    envelope id. `unreadable` holds each such version's `(object_type, envelope_id)`, named by those alone.

    `cache`, where given, is the local record cache the records were read from, when no full pull
    in the run completed to replace them: the message then says how that cache clears.
    """

    def __init__(self, records, *, cache: str | None = None, unreadable=()) -> None:
        self.records = tuple(sorted(set(records)))
        self.unreadable = tuple(sorted(set(unreadable)))
        self.cache = cache
        held_by = []
        if self.records:
            named = "; ".join(f"{object_type} record: envelope {envelope!r} and payload {payload!r}"
                              for object_type, envelope, payload in self.records)
            held_by.append(f"{len(self.records)} record(s) whose envelope and payload ids are not one string "
                           f"({named}), so which object each certifies cannot be told")
        if self.unreadable:
            named = "; ".join(f"{object_type} record {object_id!r}" for object_type, object_id in self.unreadable)
            held_by.append(f"{len(self.unreadable)} record(s) in a version this engine cannot read, under a type and "
                           "envelope id it holds a readable version of, in the record cache or earlier in the pull "
                           f"({named}), refused whatever is served after it under them, so a version served of each "
                           "cannot be read and the readable version held may be superseded")
        held = (
            f" They are held in the local record cache ({cache!r}, the verity_watermark_path setting), and this run "
            "completed no full pull that could replace it. A later run replaces such a record when its delta serves "
            "the record corrected under the same type and envelope id, and nothing after it under them, and completes, "
            "or when a full pull completes without serving such a record; the run asks for that full pull itself when "
            "its delta serves no such record, so a delta that serves the correction and then fails leaves the record "
            "to that full pull. A pull that serves such a record refuses the set as served. Deleting the file clears "
            "the cache now. Correct a record where it is produced if it is still served there"
        ) if cache else " Correct the record where it is produced"
        if self.unreadable:
            held += ", or run an engine that reads its version"
        super().__init__(
            f"the certified set is refused: it holds {', and '.join(held_by)}, and laying the set could leave a column "
            "less protected than its certification, or read an object as certified that is not. Nothing certified "
            f"was laid.{held}, or set no verity_records_url to enrich local-only on purpose."
        )


def require_certified(certified, settings) -> None:
    """Refuse when a deployment ASKED for a certified corpus and has none to stand on.

    Fail-soft is right for freshness and wrong for grounding. With `verity_records_url` set, an
    unreadable corpus means every answer is composed without the meanings a human certified -- and
    it looks exactly like a healthy ungrounded engine, which is why nothing caught it. Beacon gates
    its own grounded arm on `expect_records` for this reason; this is the engine doing the same for
    itself.

    Not raised on emptiness: a tenant that has certified nothing, an unconfigured local run, and a
    failed pull that degraded to a populated cache all keep `available` True. Only "we asked and
    came away with nothing" refuses.
    """
    if getattr(settings, "verity_records_url", None) and not certified.available:
        raise RuntimeError(
            "certified records were configured but could not be read, so this run would be "
            "grounded on nothing while looking healthy. The per-event log above names the cause by "
            "its kind and status (a 401 and an outage are different problems). Set no "
            "verity_records_url to run local-only on purpose."
        )


def fetch_certified_records(settings) -> CertifiedSet:
    """The certified set: whatever was cached locally, brought up to date from Verity.

    The pull is incremental (`since` watermark) and `enrich` is a from-scratch rebuild, so before
    M18 a second run overlaid an empty delta onto a fresh profile and silently lost every certified
    record -- and with it `_protected`, which is what stops the LLM re-guessing the meaning a human
    certified. Measured live: pull 1 returned 38 records, pull 2 returned 0.

    So a delta is now merged into a locally persisted set rather than being mistaken for one. Two
    things follow, and both are the point rather than side effects:

    * **an outage degrades to last-known-good.** Fail-soft used to mean "lose every certified
      record"; returning the cached set is what makes it mean what it says.
    * **the set is periodically re-pulled in full.** A withdrawal is invisible to a delta --
      `latest_certified_versions` drops a deprecated record rather than tombstoning it -- so merging
      forever would ground on meaning Verity has withdrawn. Verity's own comment
      (`routes.rs:6452`) calls the periodic full pull the safety net; this is mnemiq performing it.

    Fail-soft on reading, not on what is read: a set holding a record whose envelope and payload
    name different objects raises `CertifiedSetRefused`, and nothing of it is laid; nothing of it is
    cached but such a record served under the type and envelope id of a readable record the cache
    holds, which is recorded after that one, the watermark unchanged, so that a run that cannot reach
    Verity reads the cache as one holding such a record (below), and is refused too. Every
    record Verity serves is read for its ids as it is served, so a pull that serves one is refused
    whether or not it completes, whatever its delta serves after it under the same identity; and an
    answer with no list of records, or with a `next_cursor` that is neither a string nor null, is a
    page that failed, never an empty last page. A delta replaces a cached record it serves under the
    same type and envelope id, but cannot withdraw one. So the cache's own such records are read
    before a delta is merged onto it, and where one is the cache's alone, after a delta that failed
    or that completed without its last record under the same identity reading with agreeing ids,
    one full pull is made, and its set is read as any full pull's: laid where it holds no such
    record, refused where Verity still serves one, and refused naming the cache where it does not
    complete. A records URL carrying `since` or `cursor`, which the pull sets itself, is refused
    before the cache is read.

    A record the engine cannot read is dropped and named, and the rest of the set laid, where no
    readable version of it is held. Where one is, under the same type and envelope id, in the cache
    or earlier in the pull, the set is refused as served, as for a record whose ids differ, whether
    or not the pull completes and whatever it serves after it under the same identity: Verity serves
    the version it certifies now, so the readable version held is superseded, and laid, it would
    stand an attestation that no longer holds in the current one's place. A cache an earlier engine
    wrote from a full pull can hold such a version after a readable one; it is read as the cache's
    record whose ids differ is. Where the cache holds the readable version, the refused pull records
    the other after it, the watermark as it was, so the cache is read so too: a run that cannot
    reach Verity is refused rather than laying the readable version. Each type and envelope id lays
    one record, the last served, or the last the cache holds. A record whose type and envelope id
    cannot be read as two strings cannot be matched to any record it would replace or withdraw, so
    the page holding it is a page that failed.

    One pull of a record cache runs at a time. A pull writes what it computed from the cache as it
    read it before asking Verity, so of two pulls interleaved, the one that wrote last undid what the
    other wrote, a version a refusal recorded included, and a run that then could not reach Verity
    laid the readable record. So a pull of a records URL holds an exclusive lock on a file beside the
    cache (`_cache_lock`) from before the cache is read until the pull ends, the one full pull
    included; a second pull of the same cache, in this process or another, waits for the first to
    end, saying so, then reads the cache as the first left it. The wait has no deadline of its own,
    and the lock is freed when the process holding it ends. Where the lock cannot be taken, nothing
    is pulled: a warning, and no certified set, so a run that needs one stops; but a pull that cannot
    take the lock because the cache's directory is missing or read-only goes on without it and writes
    nothing.
    """
    # Taken here, once: the one full pull (`_full_pull_for`) re-enters `_fetch_certified_records` under it, and a lock
    # is the open file's, so taken again there on a new one it would wait on itself.
    with _cache_lock(_watermark_path(settings) if getattr(settings, "verity_records_url", None) else None) as go_on:
        return _fetch_certified_records(settings, force_full=False) if go_on else CertifiedSet([], available=False)


def _fetch_certified_records(settings, *, force_full: bool) -> CertifiedSet:
    written = getattr(settings, "verity_records_url", None)
    if not written:
        # Unconfigured is a supported deployment, not an outage: a local run grounds on whatever
        # the local digest produced and never asked Verity for anything.
        return CertifiedSet([], available=True)
    # Asked for, and named, as urllib reads it: whitespace at the ends stripped, so a page's parameters follow the URL
    # itself. The sidecar keeps the setting as written, as it always has.
    url = written.strip()
    if problem := verity_url_problem(url):
        # Refused at startup (`Settings.assert_verity_urls`) and by every Verity call (`verity_http`); refused here too,
        # before the sidecar is read or written, for a caller that skipped the startup check.
        logger.warning("verity_records_url %r %s; enriching local-only", shown_url_setting(url), problem)
        return CertifiedSet([], available=False)
    if preset := _pull_parameters_in(url):
        # The pull sets `since` and `cursor` itself, and one in the URL would be sent on every page: a full pull, the
        # one made to replace the cache included, would be answered as a delta and taken for the whole set. Refused
        # rather than dropped from the URL, as a URL the pull cannot use as written is above: the setting says what it
        # asks for, and the operator corrects it. Before the sidecar is read or written.
        logger.warning("verity_records_url %r carries %s; the pull sets `since` and `cursor` itself, so a records URL "
                       "must carry neither: there is no certified set, and a run that needs one, as mnemiq enrich "
                       "does, stops", shown_url_setting(url),
                       " and ".join(f"`{name}`" for name in preset))
        return CertifiedSet([], available=False)

    complaint = _url_complaint(url)
    if complaint:
        # Said once, before the pull, because the symptom otherwise is either a 400 on every page
        # or -- worse -- a pull that drains and has quietly stopped being incremental.
        #
        # A WARNING and not a refusal, and that is a judgement about the PATH only: a proxy in
        # front of Verity may legitimately serve this endpoint somewhere else, so the engine is
        # not entitled to overrule the operator. No such legitimacy exists for the `#` cause --
        # urllib cuts the URL client-side before anything is sent, so no deployment makes that
        # shape work -- and this comment must not be read as covering it.
        logger.warning("verity_records_url %r %s", shown_url_setting(url), complaint)

    cache_path = _watermark_path(settings)
    # Whatever an earlier engine wrote under a URL holding a credential goes from the sidecar
    # first, for every URL the pull goes on to use, whatever it then meets: a clean feed that
    # fails and serves its cached records leaves none behind.
    _forget_credentials(cache_path)
    if not _cacheable(written):
        cache_path = None   # pulled whole every run, nothing read or written for it
    cached, watermark, synced_at = _read_cache(cache_path, written)

    full = force_full or _needs_full_sync(cached, watermark, synced_at, settings)
    since = None if full else watermark
    page_size = getattr(settings, "verity_page_size", 500)

    pulled: list[dict] = []
    cursor: str | None = None
    latest_watermark: str | None = None
    fully_drained = False
    asked: set[str] = set()
    for _ in range(_MAX_PAGES):
        page_url = _page_url(url, since, cursor, page_size)
        # Keyed on what is SENT, not on what was built. With a `#` in the configured URL the
        # built string differs every page -- it carries a fresh cursor, after the `#` -- while
        # urllib cuts the request line there, so the identical request goes out each time.
        # Measured: keyed on the built string, that case sent 10000 requests with one distinct
        # selector and this guard never fired, which is the pathology it exists to stop.
        sent = page_url.split("#", 1)[0]
        if sent in asked:
            # A cursor that does not advance. `_MAX_PAGES` bounds this and does not DIAGNOSE it:
            # the loop re-requested one identical URL ten thousand times before giving up, which
            # is ten thousand hits on Verity to reach "pull incomplete". Two causes, both real --
            # a server repeating a cursor, and a `#` in the configured URL dropping the one we
            # send -- and neither is helped by asking again.
            logger.warning(
                "the certified pull was about to request a page it has already fetched (%s), "
                "so the cursor is not advancing -- either verity repeated one, or a `#` in "
                "verity_records_url is dropping the one we send. Stopping here rather than "
                "asking up to %d more times",
                shown_url_setting(sent), _MAX_PAGES - len(asked),
            )
            break
        asked.add(sent)
        payload = _get_records(settings, page_url)
        if payload is None:
            break  # a page failed -> keep what we have; do NOT advance the watermark
        if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
            # Not a page of records: an error object, or `records` absent, null or not a list. Read as an empty last
            # page it would end a full pull with nothing, replace the cache with nothing and lay nothing certified, so
            # it is a page that failed. Named by its shape only, never its content.
            logger.warning("verity answered %s with no list of records (%s); the pull is incomplete",
                           shown_url_setting(sent), type(payload).__name__ if not isinstance(payload, dict)
                           else f"records: {type(payload.get('records')).__name__}")
            break
        pulled.extend(payload["records"])
        if unidentified := sum(_identity(item) is None for item in payload["records"]):
            # A record whose type and envelope id cannot be read cannot be matched to the cached record it would replace,
            # nor told from one a full pull withdraws: read as part of a page, a full pull answered with nothing else
            # would replace the cache with nothing it could read. So it is a page that failed, and what it served is
            # still read for its ids below. Verity serves every record with both as strings. Named by count only.
            logger.warning("verity answered %s with %d record(s) whose type and envelope id cannot be read; the pull "
                           "is incomplete", shown_url_setting(sent), unidentified)
            break
        if payload.get("watermark"):
            latest_watermark = payload["watermark"]
        cursor = payload.get("next_cursor")
        if cursor is not None and not isinstance(cursor, str):
            # Verity continues with the next offset as a string and ends with null; absent or empty ends the pull too.
            # Any other value, read as the end, would take a part of the set for all of it, so it is a page that failed,
            # and what it served is still read for its ids below. Named by its type only.
            logger.warning("verity answered %s with a next_cursor that is not a string (%s); the pull is incomplete",
                           shown_url_setting(sent), type(cursor).__name__)
            break
        if not cursor:
            fully_drained = True
            break

    # Every record Verity served is read for its ids as it is, before a later record of its identity can merge it away
    # and whether or not the pull completed: Verity serving such a record refuses the set.
    served_differing = _differing(pulled)
    # And the cache's own such records, found before a delta is merged onto it: the merge keeps one record per type and
    # envelope id, and a cache an earlier engine wrote can hold two under one, so it could drop such a record unread.
    cached_mismatched = [] if full else [item for item in cached if _differing([item])]
    # And every record Verity served that cannot be read, for whether a readable version of it is held, under the same
    # type and envelope id, in the cache or earlier in the pull. Verity serves the version it certifies now: laid in
    # its place, the readable one would stand on an attestation that no longer holds, free to lower a column's level,
    # and dropped with it, the record's columns would be left to the model. So such a version refuses the set as a
    # record whose ids differ does, as served, whether or not the pull completed and whatever it served after it.
    superseding = _unreadable_after_readable(pulled, cached)
    if not fully_drained:
        if served_differing or superseding:
            _record_refused(cache_path, written, cached, pulled, watermark=watermark, synced_at=synced_at)
            raise CertifiedSetRefused([*served_differing, *_differing(cached_mismatched)], unreadable=superseding)
        # A partial pull cannot be merged: an incremental one has an unknown tail, and a full one
        # would silently truncate the set. Serve what we last knew and leave the sidecar alone.
        logger.warning(
            "verity pull incomplete; serving %d cached certified records", len(cached))
        # Degraded freshness is not absence. A populated cache still grounds the engine, so it
        # stays available; an EMPTY one means we asked for a corpus and have none, which is the
        # state a configured deployment must not answer from silently.
        try:
            # Read as any set is: a version the cache holds that cannot be read after a readable one under the same
            # type and envelope id, as a refused pull records it (`_record_refused`) and a cache an earlier engine
            # wrote from a full pull can hold it, refuses it as a record whose ids differ does, naming the cache.
            records, skipped = _parse(cached, cache=cache_path)
        except CertifiedSetRefused as refused:
            if full:
                raise
            # A failed delta shows nothing Verity serves now, so the cache's record is read as the cache's alone.
            return _full_pull_for(refused, settings)
        return CertifiedSet(records, available=bool(cached), skipped=skipped)

    if served_differing or superseding:
        # Refused as served, before a delta's records are merged onto the cache, where a later record of its identity
        # would take its place unread; named with it, each such record the cache holds. Nothing served is cached, but
        # for a version that cannot be laid, one this engine cannot read or one whose ids differ, of a record the cache
        # holds readable, recorded after it (`_record_refused`).
        _record_refused(cache_path, written, cached, pulled, watermark=watermark, synced_at=synced_at)
        raise CertifiedSetRefused([*served_differing, *_differing(cached_mismatched)], unreadable=superseding)
    # The cache's alone: the delta completed and its last record under the type and envelope id of each, if any, does
    # not read with agreeing ids, so it repairs nothing, and the one full pull is made before the sidecar is written.
    unreplaced = _differing(_not_replaced(cached_mismatched, pulled))
    # So too where the cache holds a version that cannot be read after a readable one under a type and envelope id,
    # as a refused pull records it (`_record_refused`) and a cache an earlier engine wrote from a full pull can hold
    # it, and the delta serves nothing under them: the merge would keep the later, which cannot be read, and the
    # readable one is superseded. (A version that cannot be read, served under them, refused the set above, the cache
    # holding a readable one.)
    stale = set() if full else set(_unreadable_after_readable(cached))
    outdated = _identities(_not_replaced([item for item in cached if _identity(item) in stale], pulled))
    if unreplaced or outdated:
        return _full_pull_for(CertifiedSetRefused(unreplaced, unreadable=outdated), settings)
    # One record for each type and envelope id, the last served: a full pull is cached as served, less the earlier
    # versions of any it served again, and a delta's merge keeps the last.
    records = _latest(pulled) if full else _merge(cached, pulled)
    # Read before the sidecar is written; every record whose ids differ was refused, or sent to the full pull, above. A
    # set refused here (`CertifiedSetRefused`) leaves the sidecar, and its watermark, as they were.
    parsed, skipped = _parse(records)
    if cache_path:
        _write_cache(
            cache_path, written, records,
            watermark=latest_watermark or watermark,
            # Only a FULL pull renews the window. If a delta renewed it the window would never
            # expire, the full re-sync would never run, and the withdrawal gap would be permanent
            # while looking fixed.
            synced_at=_now_iso() if full else synced_at,
        )
    return CertifiedSet(parsed, available=True, skipped=skipped)


def _full_pull_for(refused: CertifiedSetRefused, settings) -> CertifiedSet:
    """The one full pull made for records of the cache alone (`refused`): those whose ids differ, after a delta that
    failed or that completed without its last record under the type and envelope id of each reading with agreeing ids (a
    record that cannot be read repairs nothing), and versions that cannot be read held after a readable one under a
    type and envelope id, after a delta that failed or that served nothing under them. A delta replaces a cached record
    it serves under the same type and envelope id, but cannot withdraw one, so a record the producer withdrew stays
    until a full pull replaces the cache: one is made now, rather than refusing each run until the re-sync window ends.
    It is read as any full pull is, and makes no other: refused if it serves such a record, refused naming the cache if
    it does not complete."""
    if refused.records:
        logger.warning("the record cache holds %d record(s) whose envelope and payload name different objects (%s); "
                       "pulling the certified set in full to replace it", len(refused.records),
                       "; ".join(f"{t} {e!r}/{p!r}" for t, e, p in refused.records))
    if refused.unreadable:
        logger.warning("the record cache holds %d record(s) in a version this engine cannot read after a readable one "
                       "(%s); pulling the certified set in full to replace it", len(refused.unreadable),
                       "; ".join(f"{t} {i!r}" for t, i in refused.unreadable))
    return _fetch_certified_records(settings, force_full=True)


def _record_refused(path: str | None, url: str, cached: list, pulled: list, *,
                    watermark: str | None, synced_at: str | None) -> None:
    """Where a pull is refused: each version it served that cannot be laid, one this engine cannot read or one whose ids
    differ, under the type and envelope id of a record the cache holds readable. The last such version served under the
    identity is recorded in the cache after the records it holds, taking the place of any version the cache held under
    the identity that cannot be laid, its readable records there kept, and the watermark and the time of the last full
    pull as they were: so the cache holds the latest version refused, of either kind. Nothing else is written, and
    nothing under an identity the cache holds nothing readable under, or under which it holds that version so already.

    The cache then holds a record every path refuses, as a cache an earlier engine wrote can: a run that cannot reach
    Verity is refused naming it, rather than laying the readable version, and the next pull, asking from the same
    watermark, is served the version again or what replaced it. A write that fails is said, naming each version not
    recorded."""
    if not path:
        return
    served = {key: item for item in pulled if (key := _identity(item)) is not None and not _readable(item)}
    held = {key for item in cached if (key := _identity(item)) in served and _readable(item)}
    # Under each, the cache's readable records and then the version served last, in the place of any it held there that
    # cannot be laid; an identity under which the cache holds them so already, compared as JSON (where 1 is not true),
    # is not written again. The cache's records under them are gathered in one reading of it, in order.
    under: dict[tuple[str, str], list] = {key: [] for key in held}
    for record in cached:
        if (key := _identity(record)) in under:
            under[key].append(record)
    versions = {key: item for key, item in served.items()
                if key in held and _json(under[key]) != _json([*filter(_readable, under[key]), item])}
    records = [*(item for item in cached if _identity(item) not in versions or _readable(item)), *versions.values()]
    if versions and not _write_cache(path, url, records, watermark=watermark, synced_at=synced_at):
        logger.warning("the record cache could not record %s, a version this engine cannot read, or whose ids "
                       "differ, of a record it holds readable: it is not recorded, and the cache holds under it what "
                       "it held before",
                       ", ".join(_name(*key) for key in sorted(versions)))


def _json(value) -> str:
    """`value` as JSON, its keys in order: two values read from JSON are one where these are, and only there. Python's
    own comparison takes 1, 1.0 and true for one."""
    return json.dumps(value, sort_keys=True)


def apply_certified_set(snapshot: Snapshot, certified: CertifiedSet
                        ) -> tuple[Snapshot, dict[str, frozenset[str]]]:
    """A pull result, laid onto a snapshot: the overlay, what the corpus PINS, and what it lost.

    What it pins is per field: each column a record was laid on, by id, maps to the meaning fields
    that record states (`stated_meaning`), the ones `enrich_semantic` then leaves as the overlay
    laid them. A field the record is silent on is the model's to write, as on a column with no
    record: a record of a column's business names alone leaves its `pii_level`, which
    `build_access_policy` masks and denies by, to the model.

    Every product caller wrote these three steps out itself -- apply the records, derive
    `_protected` from the same list, and ignore the rest of the set -- so `cli`, `eval/run` and
    `eval/bird_runner` each carried the same five lines. That is why this exists rather than a
    keyword on `apply_certified`: a fact the pull learns has to reach the snapshot through ONE
    step, or it reaches two callers of three and reads as a guarantee (**M79**, and M11 one
    week later).

    `apply_certified` stays a pure overlay of the records it is HANDED. The unreadable ones are a
    fact about the pull, not about the records that arrived, and this is the seam where a pull
    meets a snapshot -- so the job is written here.
    """
    snapshot = apply_certified(snapshot, certified.records)
    if certified.skipped:
        # M2's lesson, and M10's: a security-relevant loss belongs in the structured run record.
        # A dropped column record leaves the LLM's guessed `pii_level` standing, which
        # `build_access_policy` reads -- so this is the difference between an un-masked column
        # somebody can be asked about afterwards and one nobody can.
        logger.warning(
            "%d certified record(s) could not be read and were dropped; the columns they "
            "described keep their locally guessed meaning: %s",
            len(certified.skipped), ", ".join(certified.skipped),
        )
        snapshot = snapshot.model_copy(update={"jobs": [*snapshot.jobs, Job(
            id="certified:record_unreadable",
            source_id=snapshot.source_id,
            kind="certified_record_unreadable",
            status="refused",
            checkpoints=list(certified.skipped),
        )]}, deep=True)
    # Keyed as `apply_certified` lays a column record, on its payload's id, the last record for a column winning. A
    # level is the record's to keep from the model only where the record names who certified it: the model is asked for
    # any other, and its answer is read beside the record's (`enrich_semantic`).
    protected = {r.payload.id: stated_meaning(r.payload) - (frozenset() if _is_attested(r) else {"pii_level"})
                 for r in certified.records if r.envelope.object_type == "column"}
    return snapshot, protected


def _url_complaint(url: str) -> str | None:
    """What is wrong with this records URL for an INCREMENTAL pull, if anything.

    Two different problems, and only one of them is about the path:

    * **the wrong endpoint.** Compared on the parsed PATH, not the whole string: `_page_url`
      appends its parameters with `"&" if "?" in url else "?"`, so a records URL that already
      carries a query string is a shape this module supports, and an `endswith` over the raw URL
      called every one of them misconfigured.
    * **a `#` anywhere.** MEASURED, not reasoned: `_page_url` appends `?since=...&limit=...`
      AFTER the `#`, and `urllib` cuts the request line at the first `#` -- so
      `.../records/open#frag` requests `/api/semantic/records/open` with no parameters at all,
      on every page. That is the silent full-dump-merged-as-a-delta this warning exists to
      announce, wearing the correct path, and the first version of this check called it fine.
      A BARE trailing `#` does the same and parses to an empty fragment, which the second
      version then called fine as well.
    """
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    # `"#" in url`, not `parts.fragment`: a trailing bare `#` splits to an EMPTY fragment, which
    # is falsy, while urllib still cuts the request line there and the parameters are still lost.
    # Measured: `.../records/open#` and `.../records/open?tenant=acme#` both went unwarned while
    # sending no `since` at all. The property is that the URL carries a `#`, not that anything
    # follows it.
    if "#" in url:
        return (
            "contains a `#`; the pull appends `since`, `cursor` and `limit` after it and urllib "
            "drops everything from there, so every page is requested unparameterised. What that "
            "looks like depends on the corpus and on what is cached: a full dump merged as "
            "though it were a delta if the corpus fits one server page; otherwise a pull that "
            "stops on finding itself about to re-request a page it already fetched, and then "
            "serves the last cached set -- or, with no cache, refuses the run outright"
        )
    if not parts.path.rstrip("/").endswith(CERTIFIED_RECORDS_PATH):
        return (
            f"has the path {parts.path!r}, not {CERTIFIED_RECORDS_PATH}; only that endpoint "
            "accepts `since`, so a pull against any other one is not incremental however well "
            "it appears to work"
        )
    return None


def _record_identity(item: dict) -> tuple[str, str]:
    envelope = item.get("envelope") or {}
    return (envelope.get("object_type") or "", envelope.get("object_id") or "")


def _merge(cached: list[dict], delta: list[dict]) -> list[dict]:
    """Cached set updated by a delta, keyed on `(object_type, object_id)`.

    That pair is the identity Verity itself uses -- its own uniqueness is
    `(tenant, object_type, object_id, version_hash)`, and `object_id` alone does not identify a
    record (`loss_ratio` is legitimately both a metric and a glossary definition; Verity's D124 was
    exactly this mistake on its side of the wire).
    """
    by_identity = {_record_identity(item): item for item in cached}
    for item in delta:
        by_identity[_record_identity(item)] = item
    # Sorted so the sidecar's bytes are stable across runs that changed nothing.
    return [by_identity[key] for key in sorted(by_identity)]


def _identity(item) -> tuple[str, str] | None:
    """A record's type and envelope id, read as two strings, or None where they cannot be: the record is not an object,
    its envelope is not one, or its type or envelope id is absent or not a string. Never hashes a container."""
    envelope = item.get("envelope") if isinstance(item, dict) else None
    named = (envelope.get("object_type"), envelope.get("object_id")) if isinstance(envelope, dict) else None
    return named if named and all(isinstance(part, str) for part in named) else None


def _readable(item) -> bool:
    """Whether `item` reads as a certified record, its ids agreeing where its type's payload carries an id."""
    try:
        CertifiedRecord.model_validate(item)
    except Exception:  # unreadable, as `_parse` reads it
        return False
    return True


def _identities(items: list) -> set[tuple[str, str]]:
    """The type and envelope id of each of `items` that has both as strings (`_identity`)."""
    return {key for item in items if (key := _identity(item)) is not None}


def _name(object_type: str, object_id: str) -> str:
    """How a run names a record by its type and envelope id (`CertifiedSet.skipped`). A record that can be read has one
    of the contract's types, none of which holds a colon, so its name is its own."""
    return f"{object_type}:{object_id}"


def _last_by_identity(items: list) -> dict[tuple[str, str], int]:
    """The index of the last of `items` under each type and envelope id, the one `_merge` keeps."""
    return {key: index for index, item in enumerate(items) if (key := _identity(item)) is not None}


def _latest(items: list) -> list:
    """`items` holding one record under each type and envelope id, the last, in its place, as `_merge` keeps one; a
    record whose type and envelope id cannot be read stays as it is."""
    last = _last_by_identity(items)
    return [item for index, item in enumerate(items) if last.get(_identity(item), index) == index]


def _after_readable(readings, held=frozenset()) -> set[tuple[str, str]]:
    """Of `readings`, each a type and envelope id (None where they cannot be read) and whether its record can be read,
    in the order the records were served or cached: each type and envelope id under which a record that cannot be read
    follows a readable one, or under which `held` names a readable one held elsewhere."""
    readable, after = set(held), set()
    for key, reads in readings:
        if key is None:
            continue
        if reads:
            readable.add(key)
        elif key in readable:
            after.add(key)
    return after


def _unreadable_after_readable(items: list, cached: list = ()) -> list[tuple[str, str]]:
    """The type and envelope id of each record of `items` this engine cannot read where it holds a readable version:
    before it in `items`, under the same type and envelope id, or in `cached`. A record whose ids differ is not one (it
    refuses the set as such), nor one whose type and envelope id cannot be read (it fails its page). `cached` is read
    only under the types and envelope ids of such records."""
    readings = []
    for item in items:
        if (key := _identity(item)) is not None:
            reads = _readable(item)
            if reads or not _differing([item]):
                readings.append((key, reads))
    unread = {key for key, reads in readings if not reads}
    held = {key for item in cached if (key := _identity(item)) in unread and _readable(item)}
    return sorted(_after_readable(readings, held))


def _not_replaced(cached: list, delta: list) -> list:
    """The records of `cached` that `delta` does not replace with a record that can be read: under the same type and
    envelope id, the delta's last record, the one `_merge` keeps, must read, its ids agreeing. One that cannot be read
    repairs nothing. Compared as strings: a type or id that is not one never names a record a delta replaces."""
    if not cached:
        return []
    last = _last_by_identity(delta)
    return [item for item in cached
            if not ((key := _identity(item)) in last and _readable(delta[last[key]]))]


def _parse(items: list[dict], *, cache: str | None = None) -> tuple[list[CertifiedRecord], tuple[str, ...]]:
    """The records laid, and the identities of the ones that could not be read.

    One record is laid for each type and envelope id: the last of `items` under them, as `_merge` keeps one, so a set
    holding two versions of an object lays the later, as an empty delta and an outage then lay it. A record whose type
    and envelope id cannot be read is read on its own.

    The identity is read off the ENVELOPE, which is a plain dict here and survives a payload that
    does not validate -- so the caller learns WHICH column silently kept its guess, rather than
    only that something was dropped. A record whose envelope is unusable too has no name to give
    and says so, because a count with no identity is still better than a log line nobody reads.

    Two exceptions sink the batch (`CertifiedSetRefused`, naming `cache` where the items are that
    cache's), once every record has been read, naming each: a record whose envelope and payload
    name different objects, and a record that cannot be read after a readable one under the same
    type and envelope id, as a refused pull records one in the cache (`_record_refused`) and a cache
    an earlier engine wrote from a full pull can hold one. A refused pull records a record whose ids
    differ, too.
    """
    out: list[CertifiedRecord] = []
    skipped: list[str] = []
    differing: list[tuple[str, str, str]] = []
    readings: list[tuple[tuple[str, str] | None, bool]] = []
    last = _last_by_identity(items)
    for index, item in enumerate(items):
        key = _identity(item)
        laid = last.get(key, index) == index
        try:
            record = CertifiedRecord.model_validate(item)
        except ValidationError as exc:
            ids = [(error.object_type, error.envelope_id, error.payload_id) for error in _errors_raised(exc)
                   if isinstance(error, RecordIdsDiffer)]
            if ids:
                differing.extend(ids)
                continue
            readings.append((key, False))
            if laid:
                _skip(item, exc, skipped)
        except Exception as exc:  # one malformed record must not sink the batch
            readings.append((key, False))
            if laid:
                _skip(item, exc, skipped)
        else:
            readings.append((key, True))
            if laid:
                out.append(record)
    unreadable = _after_readable(readings)
    if differing or unreadable:
        raise CertifiedSetRefused(differing, cache=cache, unreadable=unreadable)
    return out, tuple(sorted(skipped))


def _differing(items: list) -> list[tuple[str, str, str]]:
    """Each record among `items` whose envelope and payload name different objects, as `_parse` names it; nothing
    else is reported, and nothing logged, since `_parse` reads the set that is kept. A record that cannot be read at all
    is not one: `_parse` drops it and names it as unreadable, and it must not stop the pull here first."""
    differing = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            CertifiedRecord.model_validate(item)
        except ValidationError as exc:
            differing.extend((error.object_type, error.envelope_id, error.payload_id) for error in _errors_raised(exc)
                             if isinstance(error, RecordIdsDiffer))
        except Exception:  # unreadable, as `_parse` reads it
            continue
    return differing


def _refuse_records_whose_ids_differ(records) -> None:
    """The records handed to the overlay or read for concept schemes, held to the contract's rule again
    (`ids_agree`): a record built without validation, or changed after it, can carry ids that differ. The list is
    refused whole, as the pull refuses a set, before anything is laid or read from it."""
    differing = [(r.envelope.object_type, shown_id(r.envelope.object_id), shown_id(getattr(r.payload, "id", None)))
                 for r in records if r.envelope.object_type in PAYLOAD_ID_TYPES
                 and not ids_agree(r.envelope.object_id, getattr(r.payload, "id", None))]
    if differing:
        raise CertifiedSetRefused(differing)


def _errors_raised(exc: ValidationError) -> list:
    """The exceptions a model's validators raised, as `ValidationError` carries each: the `error` of its context."""
    return [(detail.get("ctx") or {}).get("error") for detail in exc.errors()]


def _skip(item, exc: Exception, skipped: list[str]) -> None:
    """`item` dropped and named, by its type and envelope id, a type or id that is not a string as a refusal shows one
    (`shown_id`), never a container's contents. The log names, too, the place and kind of each error (`_unread`), and
    never the exception's text, which quotes the values the record gives, a column's codes among them: a version the
    record cache holds is read, and logged, again on every run that cannot reach Verity."""
    object_type, object_id = _record_identity(item) if isinstance(item, dict) else ("", "")
    identity = _name(shown_id(object_type), shown_id(object_id)) if object_type or object_id else _UNIDENTIFIED
    logger.warning("skipping unreadable certified record %s: %s", identity, _unread(exc))
    skipped.append(identity)


def _unread(exc: Exception) -> str:
    """What `exc` found unreadable in a record: the place and kind of each error pydantic reports (`pii_level:
    string_type`), or for any other exception its type alone. A place is named by the contract's field names and list
    positions; any other part of it, a key the record chose among them, as `<key>`."""
    if not isinstance(exc, ValidationError):
        return type(exc).__name__
    return "; ".join(f"{_place(error['loc'])}: {error['type']}" for error in exc.errors(include_input=False))


def _place(loc: tuple) -> str:
    """A pydantic error's location as `_unread` names it; the record's own, where it is empty."""
    named = _contract_names()
    return ".".join(str(part) if isinstance(part, int) or part in named else "<key>" for part in loc) or "(the record)"


@functools.cache
def _contract_names() -> frozenset[str]:
    """The names the contract gives the parts of a record, as a pydantic error's location spells them: every property
    in the record's JSON schema, and the payload types' names, by which an error under the payload is located."""
    names: set[str] = {payload_type.__name__ for payload_type in PAYLOAD_TYPES.values()}
    pending: list = [CertifiedRecord.model_json_schema()]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if isinstance(node.get("properties"), dict):
                names.update(node["properties"])
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return frozenset(names)


def _needs_full_sync(cached, watermark, synced_at, settings) -> bool:
    if not cached or not watermark or not synced_at:
        # Includes the upgrade path: a legacy sidecar holds a watermark and no records, and asking
        # for a delta with nothing to merge it into is the defect this function exists to prevent.
        return True
    window = getattr(settings, "verity_full_resync_after_secs", _DEFAULT_RESYNC_SECS)
    if window <= 0:
        return True
    age = _now_epoch() - _epoch_of(synced_at)
    return age >= window


def _pull_parameters_in(url: str) -> list[str]:
    """The query parameters the pull sets itself, `since` and `cursor`, that `url` already carries, read as Verity reads
    a query: split on `&`, escapes decoded, a name without a value counted."""
    from urllib.parse import parse_qsl, urlsplit

    named = {name for name, _ in parse_qsl(urlsplit(url).query, keep_blank_values=True)}
    return [name for name in ("since", "cursor") if name in named]


def _page_url(url: str, since: str | None, cursor: str | None, limit: int | None = None) -> str:
    from urllib.parse import urlencode

    params: dict[str, object] = {}
    if since:
        params["since"] = since
    if cursor:
        params["cursor"] = cursor
    if limit and limit > 0:
        params["limit"] = limit
    if not params:
        return url
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{urlencode(params)}"


def _watermark_path(settings) -> str | None:
    path = getattr(settings, "verity_watermark_path", None)
    if path:
        return path
    store = getattr(settings, "store_path", None)
    if store:
        return os.path.join(os.path.dirname(store) or ".", "verity-watermark.json")
    return None


def _cacheable(url: str) -> bool:
    """Whether the sidecar keeps `url`'s records: only when the URL carries no credential (`shown_url_setting`, which
    reads it as the URL setting it is, leaves it as it is), keyed by the URL as written, as every sidecar before this
    one was, so such a deployment reads its sidecar as it did and pulls a delta. A URL with a credential in it is
    pulled whole every run, and nothing is read or written
    for it. No credential-free form of it would do as its key: `names_a_credential` reads a query parameter by its name
    alone, so two feeds differing only in a parameter merely named like one (`design`, `scope_key`), or in tokens that
    scope what each returns, would share an entry, the second asking for a delta since the first's watermark."""
    return shown_url_setting(url) == url


@contextmanager
def _cache_lock(path: str | None) -> Iterator[bool]:
    """The record cache at `path` held for one pull: an exclusive lock on `<path>.lock`, a file beside it that is never
    replaced, as the cache is, nor deleted; answers whether the pull may go on. No path, no lock.

    A pull that finds the lock held waits for it, saying so in a warning, with no deadline of its own: as long as the
    pull holding it takes, which asks for each page under a socket timeout and for as many pages as the set has. The
    lock is the open file's (POSIX `flock`, as the sweep's locks are), so it is freed when its holder closes the file or
    its process ends. The file is opened for writing, or, where this account cannot write it (another account made it,
    or its file system is mounted read-only), for reading, on which a local file system takes the lock as well; a
    network one, such as NFS, may not. Where it cannot be taken, the pull goes on without it only where it cannot write
    beside the cache (`_unlocked`), and then writes nothing (`_store`): a lock file already there, in a read-only
    directory, is taken where it can be. An interruption while the pull waits closes the file, freeing the lock."""
    if not path:
        yield True
        return
    lock = None
    try:
        import fcntl  # POSIX

        try:
            # Opened for writing, as an NFS client's flock, a lock over the whole file, wants it for an exclusive lock.
            lock = os.open(f"{path}.lock", os.O_RDWR | os.O_CREAT, 0o666)
        except OSError as exc:
            if not isinstance(exc, PermissionError) and exc.errno != errno.EROFS:
                raise
            # A lock file this account cannot write: another account's in a store both write, or one on a file system
            # mounted read-only. A local file system takes an exclusive lock on a file open for reading alone, so the
            # lock is taken all the same.
            lock = os.open(f"{path}.lock", os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.warning("another pull of the record cache %r is under way; waiting for it to end", path)
            fcntl.flock(lock, fcntl.LOCK_EX)
    except (ImportError, OSError) as exc:
        problem = exc
    except BaseException:
        # Interrupted while it waits, or as the lock is granted (KeyboardInterrupt, SystemExit): the descriptor is
        # closed, and the lock with it, before the interruption goes on to the caller.
        if lock is not None:
            os.close(lock)
        raise
    else:
        problem = None
    # Answered outside the handler, so that nothing the pull raises reads as raised while handling the lock's failure.
    try:
        if problem is None:
            yield True
        elif _unlocked(path, problem):
            unlocked = _UNLOCKED.set(True)
            try:
                yield True
            finally:
                _UNLOCKED.reset(unlocked)
        else:
            yield False
    finally:
        if lock is not None:
            os.close(lock)   # frees the lock


# Set while a pull goes on without the record cache's lock (`_unlocked`), in its thread alone: `_store` then writes
# nothing.
_UNLOCKED: contextvars.ContextVar[bool] = contextvars.ContextVar("record cache pull without its lock", default=False)


def _unlocked(path: str, exc: Exception) -> bool:
    """Whether a pull of the record cache at `path`, whose lock could not be taken (`exc`), goes on without it: only
    where it cannot write beside the cache, its directory missing or read-only, as an engine before the lock went on.
    The cache is written by replacing it with a file made beside it (`_store`), and such a pull writes nothing, even
    where the directory becomes writable while it runs, so it writes nothing over another pull's. Otherwise a pull made
    without the lock could, so it is not made, and the warning says why."""
    if not os.access(os.path.dirname(path) or ".", os.W_OK):
        logger.info("the record cache %r cannot be written where it is, so its pull goes on without its lock, writing "
                    "nothing", path)
        return True
    # Named by its kind, and the system's word for it, never by the exception's text.
    logger.warning("the record cache %r could not be locked for the pull (%s%s), so nothing is pulled, as a pull made "
                   "without it could write over another pull's: there is no certified set, and a run that needs one, "
                   "as mnemiq enrich does, stops", path, type(exc).__name__,
                   f": {exc.strerror}" if getattr(exc, "strerror", None) else "")
    return False


def _store(path: str, data: dict) -> None:
    if _UNLOCKED.get():
        # A pull without the record cache's lock writes nothing, though the directory may have become writable since it
        # began: it could write over a pull that holds the lock. Refused as an unwritable file is, by its callers.
        raise PermissionError("not written: its directory could not be written when the pull began, so the pull holds "
                              "no lock on it")
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(data, handle)
    os.replace(tmp, path)      # atomic: a crash mid-write must not leave a half-set


def _forget_credentials(path: str | None) -> None:
    """Drop from the sidecar each source an earlier engine keyed by a URL holding a credential (`_cacheable`), so the
    file holds none; nothing else in it changes."""
    if not path or not os.path.exists(path):
        return
    try:
        with open(path) as handle:
            data = json.load(handle)
        sources = data.get("sources") if isinstance(data.get("sources"), dict) else data   # or a legacy sidecar
        if all(_cacheable(key) for key in sources):
            return
        kept = {key: value for key, value in sources.items() if _cacheable(key)}
        _store(path, {**data, "sources": kept} if sources is not data else kept)
    except Exception as exc:  # never fatal: the pull goes on whole
        logger.warning("verity record cache could not be cleared of a credential: %s", exc)


def _read_cache(path: str | None, url: str) -> tuple[list[dict], str | None, str | None]:
    """The cached records, watermark and last-full-sync time for this URL. Any other key of its entry is not read.

    A **legacy** sidecar -- `{"<url>": "<watermark>"}`, written before M18 -- is deliberately read
    as *watermark present, nothing to merge into*: the watermark is dropped and only the emptiness
    is returned, so `_needs_full_sync` calls for one full pull and the deployment heals itself on
    first run. Honouring that watermark would ask for a delta against no base, which is the bug.
    """
    if not path or not os.path.exists(path):
        return [], None, None
    try:
        with open(path) as handle:
            data = json.load(handle)
    except Exception as exc:  # a corrupt/unreadable sidecar just means a full pull
        logger.warning("verity record cache unreadable; full pull: %s", exc)
        return [], None, None
    source = (data.get("sources") or {}).get(url)
    if not isinstance(source, dict):
        return [], None, None
    return (
        source.get("records") or [],
        source.get("watermark"),
        source.get("synced_at"),
    )


def _write_cache(path: str, url: str, records: list[dict], *,
                 watermark: str | None, synced_at: str | None) -> bool:
    """The records and the watermark describing them, in one write; answers whether it was written.

    One file rather than two because a watermark that advanced while its records did not is exactly
    the split-brain M18 is about: the next run would ask for a delta against a set that was never
    saved.

    `synced_at`, the time of the last full pull, is written as given, absent included: only a full
    pull that completed gives the time now. A write that stamped an absent one, as a refused pull's
    recording would, would have the next run ask a delta though no full pull had completed, and a
    record Verity withdrew would stay laid for a re-sync window.
    """
    try:
        data: dict = {}
        if os.path.exists(path):
            try:
                with open(path) as handle:
                    data = json.load(handle)
            except Exception:
                data = {}          # a legacy or corrupt sidecar is replaced, not merged into
        if not isinstance(data.get("sources"), dict):
            data = {"version": _CACHE_VERSION, "sources": {}}
        data["version"] = _CACHE_VERSION
        # Only a URL with no credential in it is written here (`_cacheable`), and the file was cleared of any other
        # when it was opened (`_forget_credentials`).
        data["sources"][url] = {
            "watermark": watermark,
            "synced_at": synced_at,
            "records": records,
        }
        _store(path, data)
    except Exception as exc:  # unwritable -> the file is left as it was, never fatal
        logger.warning("verity record cache unwritable; it is left as it was: %s", exc)
        return False
    return True


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _now_epoch() -> float:
    return datetime.now(timezone.utc).timestamp()


def _epoch_of(stamp: str) -> float:
    try:
        return datetime.fromisoformat(stamp).timestamp()
    except Exception:
        return 0.0  # an unparseable stamp reads as infinitely old -> full pull


def _get_records(settings, url: str) -> dict | None:
    """GET the records with a Bearer token, refreshing once on 401.

    A 401 is the expected answer when the cached token expired server-side or the credential
    was revoked, so it earns exactly one forced refresh + retry -- never a loop. Returns None
    when the pull could not be completed.
    """
    for force_refresh in (False, True):
        token = access_token(settings, force_refresh=force_refresh)
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            # Built inside the handler: a URL urllib cannot call as written is refused (`verity_http.UrlRefused`),
            # never quoted by urllib.
            request = verity_http.build_request(url, headers=headers)
            with verity_http.urlopen(request, timeout=30) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and token is not None and not force_refresh:
                logger.info("verity rejected the token (401); refreshing once")
                continue
            # Named by its status, the endpoint as a message may show it and Verity's refusal code where the body
            # carries one (`_refusal_detail`): never by the exception's text, nor by the body's.
            logger.warning("verity records unreachable at %s (%s); enriching local-only%s",
                           shown_url_setting(url), verity_http.failure(exc), _refusal_detail(exc))
            return None
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as exc:
            logger.warning("verity records unreachable at %s (%s); enriching local-only",
                           shown_url_setting(url), verity_http.failure(exc))
            return None
    return None


# The refusal code Verity puts in its refusal envelope (`{"status": "refused", "code": ..., "message": ...}`), from a
# vocabulary of snake_case words (`unauthorized`, `invalid_page_limit`). Only such a code from a refusal's body reaches
# the log: never the body's text, which a server writes as it likes and which can echo the request's bearer token, a
# short token from its query, or a signed URL of the server's own, none of which a rule about the request URL could
# take out.
_REFUSAL_CODE = re.compile(r"[a-z]+(?:_[a-z]+)*")
_REFUSAL_CODE_CHARS = 64


def _refusal_detail(exc: "urllib.error.HTTPError") -> str:
    """The refusal code in Verity's refusal body (its `code`, in the form Verity writes one), or nothing at all; never
    the body's text.

    Read defensively and BOUNDED: this is a remote server's response, the body may already have been consumed, and
    an HTML error page from a proxy in front of Verity is no diagnosis.
    """
    try:
        # Bounded at the READ: a proxy answering a large error page to the records URL would otherwise be pulled into
        # memory in full and then thrown away.
        parsed = json.loads(exc.read(_REFUSAL_BODY_BYTES).decode("utf-8", "replace"))
    except Exception:
        return ""
    code = parsed.get("code") if isinstance(parsed, dict) else None
    if isinstance(code, str) and len(code) <= _REFUSAL_CODE_CHARS and _REFUSAL_CODE.fullmatch(code):
        return f" -- verity's refusal code: {code}"
    return ""


def certified_concept_schemes(records: list[CertifiedRecord]) -> list[ConceptScheme]:
    """The certified `concept_scheme` records as ConceptScheme objects. The records pull already
    resolved each payload to its typed form, so this is a typed filter; non-scheme records are
    ignored (definitions flow via apply_certified). A list holding a record whose envelope and payload name different
    objects raises `CertifiedSetRefused` (`_refuse_records_whose_ids_differ`), as the pull does for such a set; it
    raises nothing else."""
    _refuse_records_whose_ids_differ(records)
    return [
        record.payload
        for record in records
        if record.envelope.object_type == "concept_scheme"
        and isinstance(record.payload, ConceptScheme)
    ]


def _is_attested(record: CertifiedRecord) -> bool:
    """Is this record's certification claim backed by someone?

    `Provenance.status` is a producer-supplied string and `certifier` is optional, so a record can
    assert certification with nobody attesting it -- which is exactly what Verity published for every
    draft-certified record before its D56 fix. That is fine for meaning; it is not fine for a field
    that gates whether we harvest a column's values (register M1).
    """
    provenance = record.envelope.provenance
    return (
        provenance is not None
        and provenance.status == "certified"
        and bool((provenance.certifier or "").strip())
    )


def _classify_dimension_columns(columns: list, dimensions: list) -> tuple[list, list[str]]:
    """M135. Each column a personal dimension reads, made to require the dimension's clearance.

    Keeping the dimension out of the packet (`select_dimensions`) leaves the model free to write
    the column by name, and the decider refuses on the column, not the dimension -- so the column
    takes the dimension's level into `dimension_pii_levels`, BESIDE its own: reading it raw then
    takes every clearance that applies. Added, never chosen: two dimensions over one column at
    `pii` and `phi` require both, in either order, and a column's own level stays (Codex's review
    of the first shape, which kept the first level and let a `pii`-only identity read data a
    `phi` dimension classified).

    Answers the columns and the ids of the personal dimensions that name a column the snapshot
    does not hold -- none of their columns, or some (`first || middle` with no `middle`): hidden
    from the uncleared all the same, but some column they read requires nobody's clearance here,
    which the caller records.
    """
    by_column: dict[tuple[str, str], set[str]] = {}
    reads: dict[str, list[set[tuple[str, str]]]] = {}
    for dim in dimensions:
        if dim.pii_level not in SENSITIVE_PII:
            continue
        table = dim.source.lower()
        # Each reference as the keys it could be; every one of them takes the level, which refuses
        # more where a reading names a column the expression did not mean.
        reads[dim.id] = [{(table, name) for name in ref}
                         for ref in columns_read(dim.expression(), dim.source)]
        for keys in reads[dim.id]:
            for key in keys:
                by_column.setdefault(key, set()).add(dim.pii_level)
    out, held = [], set()
    for col in columns:
        key = (col.object_id.lower(), col.name.lower())
        levels = by_column.get(key)
        if levels:
            held.add(key)
            merged = sorted(set(col.dimension_pii_levels) | levels)
            if merged != col.dimension_pii_levels:
                logger.info("column %r requires %s by the certified dimensions over it", col.id, merged)
                col = col.model_copy(update={"dimension_pii_levels": merged})
        out.append(col)
    # Resolved where some reading of each reference is a column this snapshot holds.
    unresolved = sorted(dim_id for dim_id, refs in reads.items()
                        if not refs or any(not keys & held for keys in refs))
    for dim_id in unresolved:
        logger.warning(
            "personal dimension %r names a column of its table the snapshot does not hold, so that "
            "column requires nobody's clearance here; it is still hidden from the uncleared", dim_id,
        )
    return out, unresolved


# The overlaid fields copied as the record states them. `pii_level` and `coded_values` are
# overlaid too, through the M1/M41 checks and the coded-value rebuild in `apply_certified`.
_MEANING_AS_STATED = ("description", "semantic_type", "names", "code_scheme")


def stated_meaning(record: Column) -> frozenset[str]:
    """The meaning fields a certified column record STATES: each its payload carried (`model_fields_set`), a
    `pii_level` only when not null (M42: null is no statement of a level). `apply_certified` lays these, and
    `enrich_semantic` leaves them as laid, but for a level whose record names no certifier, which the model is still
    asked for (`apply_certified_set`). A level may not be laid as stated: a downgrade refused (M1) keeps the column's
    own, and an unrecognised level reads as the most sensitive (M41)."""
    carried = record.model_fields_set
    return frozenset(field for field in (*_MEANING_AS_STATED, "coded_values", "pii_level")
                     if field in carried and (field != "pii_level" or record.pii_level is not None))


def _relationship_key_complaint(relationship: Relationship, columns_by_table: dict[str, set[str]]) -> str | None:
    """Why `relationship` cannot be read as a join, if it cannot: a key that is not a column of its side's table
    (`left` of `from`, `right` of `to`, compared ignoring case), worded as the operator's metrics file words it. A
    side whose table this snapshot does not hold is another source's to read, not this one's."""
    for key in relationship.join_keys:
        for name, table in ((key.left, relationship.from_), (key.right, relationship.to)):
            columns = columns_by_table.get(table.lower())
            if columns is not None and name.lower() not in columns:
                return f"its key '{name}' is not a column of table '{table}'"
    return None


def _laid_id(record: CertifiedRecord) -> str:
    """The id a record's reference names (`certified_refs`, which tell a certified metric or dimension from an imported
    one). For a type whose payload carries an id, the payload's, the id the record is laid under (the contract has the
    envelope's agree); for any other type, the envelope's."""
    return record.payload.id if record.envelope.object_type in PAYLOAD_ID_TYPES else record.envelope.object_id


def warn_of_a_refused_downgrade(column_id: str, needs: Collection[str], stated: str) -> None:
    logger.warning(
        "refusing to lower pii_level on %r from %r to %r: the certified record names no "
        "certifier, and this field decides who reads the column and whether its values are kept",
        column_id, "/".join(sorted(needs)), stated,
    )


def refused_downgrade_job(source_id: str, column_ids: Iterable[str]) -> Job:
    """The run's record of the columns a certified record naming no certifier would have opened, whether that was seen
    as the record was laid or as the model answered after it (`enrich_semantic`)."""
    return Job(id="certified:pii_downgrade_refused", source_id=source_id, kind="certified_pii_downgrade_refused",
               status="refused", checkpoints=sorted(column_ids))


def apply_certified(snapshot: Snapshot, records: list[CertifiedRecord]) -> Snapshot:
    """Overlay certified MEANING onto locally-profiled STRUCTURE.

    A column's meaning (description, semantic_type, names, pii_level, coded_values, code_scheme) comes
    from the certified record, for each field the record STATES; a field it omits keeps its local
    value, and so does a null `pii_level` (M42 -- silence is not an assertion, and None reads as
    "not sensitive" to every consumer). Its structure (data_type, row/distinct/null counts) stays
    local.
    Standalone objects (definition/metric/...) are appended to their lists. A certified column
    with no local counterpart is dropped -- mnemiq grounds what is physically in the DB.

    **`pii_level` is trusted only from an attested record (M1).** An unattested one may still supply
    description, semantic_type, names, coded_values and code_scheme, and may still *raise* sensitivity --
    it simply cannot move a column OUT of `SENSITIVE_PII`, because that is the set
    `semantic.values._qualifies` gates value harvesting on. The rule is set membership against that
    same set rather than an ordering over the level strings, so the check and the gate cannot drift.

    A list holding a record whose envelope and payload name different objects is refused whole
    (`CertifiedSetRefused`) before anything is laid, however the record was built.
    """
    _refuse_records_whose_ids_differ(records)
    # A relationship is read as a join: each key a column of its side's table. One whose key is not
    # -- spelled with its table, or naming a column the table does not hold -- would be misread
    # everywhere a join is read, so it is refused whole, and no reference records it as applied.
    columns_by_table: dict[str, set[str]] = {}
    for column in snapshot.columns:
        columns_by_table.setdefault(column.object_id.lower(), set()).add(column.name.lower())
    refused = set()
    for rec in records:
        if rec.envelope.object_type == "relationship":
            complaint = _relationship_key_complaint(rec.payload, columns_by_table)
            if complaint:
                logger.warning("certified relationship '%s' not applied: %s", rec.envelope.object_id, complaint)
                refused.add(rec.envelope.object_id)
    records = [rec for rec in records
               if not (rec.envelope.object_type == "relationship" and rec.envelope.object_id in refused)]

    by_type: dict[str, list] = {}
    attested: dict[str, bool] = {}
    for rec in records:
        by_type.setdefault(rec.envelope.object_type, []).append(rec.payload)
        if rec.envelope.object_type == "column":
            # Keyed as the record is laid, and kept from the model (`apply_certified_set`): by its payload's id, the
            # last record for a column winning, so the attestation read for a column is the laid record's own.
            attested[rec.payload.id] = _is_attested(rec)

    refused_downgrades: list[str] = []
    unrecognised_levels: list[str] = []
    certified_cols = {c.id: c for c in by_type.get("column", [])}
    known = {c.id for c in snapshot.columns}
    for col_id in certified_cols:
        if col_id not in known:
            logger.warning("certified column %r not in local schema; skipped (stale/drift)", col_id)

    new_cols = []
    for col in snapshot.columns:
        cert = certified_cols.get(col.id)
        if cert is None:
            new_cols.append(col)
            continue
        coded = [CodedValue(code=cv.code, meaning=cv.meaning, source="certified")
                 for cv in cert.coded_values]
        # M42: a record supplies the meaning it STATES, and silence about a field is not a
        # statement. Every field used to be written, so a record that omitted `pii_level` set it
        # to None -- which `_qualifies` and `build_access_policy` both read as "not sensitive", so
        # a `phi` column had its values harvested into prompts and was readable raw by anyone.
        # Only the keys the payload carried are overlaid (`model_fields_set`: the record cache
        # keeps the wire dicts, so this is what the producer sent). For `pii_level` an explicit
        # null is no statement either -- the vocabulary's word for "not personal" is `none`, and
        # None is the value every consumer reads as harmless -- so absent and null are one case.
        stated = cert.model_fields_set
        states_level = cert.pii_level is not None
        stated_level = known_pii_level(cert.pii_level)
        pii_level = stated_level if states_level else col.pii_level
        # M41. `Column.pii_level` is `str | None` and this is the one producer that does not clamp
        # to the vocabulary (enrichment parses through `_in_vocabulary`), so an unrecognised value
        # used to land on the column -- and `_qualifies` gates harvesting on
        # `pii_level not in SENSITIVE_PII`, which anything unrecognised passes. That fails OPEN:
        # "personal", "sensitive", a typo'd "pii " all read as sensitive to a human and as
        # harvestable to the code. The value is recorded and read as the most sensitive.
        if states_level and stated_level is None:
            logger.warning(
                "unrecognised pii_level %r on %r (not one of %s) -- an unrecognised level must "
                "not be read as non-sensitive",
                cert.pii_level, col.id, "/".join(PII_LEVELS),
            )
            unrecognised_levels.append(col.id)
            pii_level = _MOST_SENSITIVE
        # M1. A record that names its certifier decides the level, and settles what was unsettled. One that names none
        # only adds to what reading the column takes: the column's own level and the unsettled ones stay, and another
        # sensitive one is asked for beside them (`unsettled_pii_levels`). It never replaces one, `phi` with `pii`
        # included: `pii_clearance` grants on the exact level, so a role cleared for `pii` and not `phi` would then
        # read a health column raw. Its `none` is laid only where nothing says otherwise yet, and the model is still
        # asked (`apply_certified_set`): a column enrichment left unclassified stays so.
        unsettled = col.unsettled_pii_levels
        needs = col.own_pii_levels()
        if states_level and attested.get(col.id, False):
            unsettled = []
        elif states_level and pii_level in SENSITIVE_PII:
            if needs:
                unsettled = sorted((needs | {pii_level}) - {col.pii_level})
                pii_level = col.pii_level
        elif states_level and needs:
            warn_of_a_refused_downgrade(col.id, needs, pii_level)
            refused_downgrades.append(col.id)
            pii_level = col.pii_level
        update = {"pii_level": pii_level, "unsettled_pii_levels": unsettled}
        if "coded_values" in stated:
            update["coded_values"] = coded
        update.update({field: getattr(cert, field) for field in _MEANING_AS_STATED
                       if field in stated})
        # Which of the column's meaning a person wrote: every field this record stated and laid as
        # stated, so a reader can tell a description it laid from one the column already carried,
        # which it leaves. A level is named only where the record's was laid: not where a downgrade
        # was refused, nor where an unrecognised level was read as the most sensitive.
        update["certified_fields"] = sorted(
            field for field in stated_meaning(cert)
            if field != "pii_level" or (stated_level is not None and pii_level == stated_level))
        new_cols.append(col.model_copy(update=update))

    # M135. A certified dimension's `pii_level`, read as a column's (M41): an unrecognised level
    # is recorded beside the columns' and read as `_MOST_SENSITIVE`, never as nothing.
    dimensions = []
    for dim in by_type.get("dimension", []):
        if dim.pii_level is not None:
            level = known_pii_level(dim.pii_level)
            if level is None:
                logger.warning(
                    "unrecognised pii_level %r on dimension %r (not one of %s) -- read as %r",
                    dim.pii_level, dim.id, "/".join(PII_LEVELS), _MOST_SENSITIVE,
                )
                unrecognised_levels.append(f"dimension:{dim.id}")
            dim = dim.model_copy(update={"pii_level": level or _MOST_SENSITIVE})
        dimensions.append(dim)
    if dimensions:
        by_type["dimension"] = dimensions
    new_cols, unresolved_dimensions = _classify_dimension_columns(new_cols, dimensions)

    updates: dict = {"columns": new_cols}
    # `snapshot.jobs` is this codebase's structured run record, so a security-relevant refusal goes
    # there rather than living only in a log line nobody reads (register M2's lesson). Accumulated
    # into ONE list rather than assigned per condition: two `updates["jobs"] = [*snapshot.jobs, ...]`
    # statements each rebuild from the original, so whichever ran second dropped the other's job
    # while both still logged -- the record gone, the logs reassuring. The two kinds are distinct
    # facts and both must survive: one is "the record was not trusted to lower this", the other is
    # "the record said something this field has no meaning for".
    new_jobs: list[Job] = []
    if unrecognised_levels:
        new_jobs.append(
            Job(
                id="certified:pii_level_unrecognised",
                source_id=snapshot.source_id,
                kind="certified_pii_level_unrecognised",
                status="refused",
                checkpoints=sorted(unrecognised_levels),
            )
        )
    if refused_downgrades:
        new_jobs.append(refused_downgrade_job(snapshot.source_id, refused_downgrades))
    if refused:
        new_jobs.append(
            Job(
                id="certified:relationship_key_refused",
                source_id=snapshot.source_id,
                kind="certified_relationship_key_refused",
                status="refused",
                detail="a certified relationship's join key is not a column of its side's table, so it is not applied",
                checkpoints=sorted(refused),
            )
        )
    if unresolved_dimensions:
        new_jobs.append(
            Job(
                id="certified:dimension_column_unresolved",
                source_id=snapshot.source_id,
                kind="certified_dimension_column_unresolved",
                status="refused",
                detail=(
                    "a personal dimension names a column of its table this snapshot does not hold, "
                    "so that column requires nobody's clearance here; the dimension is hidden from "
                    "the uncleared"
                ),
                checkpoints=unresolved_dimensions,
            )
        )
    if new_jobs:
        updates["jobs"] = [*snapshot.jobs, *new_jobs]
    for object_type, attr in _STANDALONE.items():
        payloads = by_type.get(object_type, [])
        if payloads:
            updates[attr] = [*getattr(snapshot, attr), *payloads]

    # M24: keep WHICH certified version supplied each piece of meaning. The envelope was in hand
    # the whole time and was dropped here, so mnemiq carried certified content it could not
    # attribute -- and an emitted trace could never name what the answer relied on, leaving
    # Verity's D131 reader with no producer. Keyed on (object_type, id) because the id alone does
    # not identify a record: `loss_ratio` is legitimately both a metric and a glossary definition,
    # which is the mistake D124 was. For a type whose payload carries an id, the id is the one the
    # record is laid under (`_laid_id`), so a reference names what was laid. An `example` record's is added where it is
    # laid (`feedback.lay.lay_certified`).
    refs = {
        (rec.envelope.object_type, _laid_id(rec)): CertifiedRef(
            object_type=rec.envelope.object_type,
            object_id=_laid_id(rec),
            version_hash=rec.envelope.version,
        )
        for rec in records if rec.envelope.object_type != "example"
    }
    if refs or snapshot.certified_refs:
        existing = {(r.object_type, r.object_id): r for r in snapshot.certified_refs}
        existing.update(refs)
        updates["certified_refs"] = [existing[key] for key in sorted(existing)]

    return snapshot.model_copy(update=updates, deep=True)

"""What a person is told when Superset, or Superset mode itself, refuses a request or cannot serve it.

Every /v1 route and the chat stream read a failure through `superset_refusal`, so no refusal ends as a 500 or as the
stream's opaque error, and each says what the person can do about it, or that nothing they can do is known to help. The
status and the sentence are chosen by the exception's type. Where a message is passed on, it is one mnemiq composed
(`mnemiq.superset.client` keeps Superset's own words in `.detail`, which goes to the log only).

A refusal of the caller, of the caller's roles, or one Superset does not explain reaches a route however deep in the
answer it was met: the runner, the proof seam and the function inventory each read it as a source that did not answer,
so the request's adapter remembers it (`SupersetSqlAdapter.terminal_refusal`) and `Runtime.ask` raises it once the
agent has answered. Superset's refusal of a table a statement reads never reaches a route: it becomes the runner's
`ExecutionError`, which the model repairs, and the grants read a refused probe as "not database-wide". This is the
backstop for any other path.
"""

from __future__ import annotations

from dataclasses import dataclass

from mnemiq.superset.binding import ConnectionNotBound
from mnemiq.superset.build_store import STORE_MISSING, BuildStoreMissing
from mnemiq.superset.client import (
    SupersetPermissionDenied,
    SupersetRefusal,
    SupersetRefusedCaller,
    SupersetToolError,
    SupersetUnavailable,
)
from mnemiq.superset.executor import SupersetCredentialMissing, SupersetReadOnly
from mnemiq.superset.extension import CatalogueRefused, ExtensionMissing, ExtensionOutdated
from mnemiq.superset.grants import GRANTS_UNREADABLE, NOT_A_BUILDER, GrantsUnreadable, NotABuilder, SupersetMisconfigured
from mnemiq.superset.payload import SupersetAccessRefused
from mnemiq.superset.settings import SupersetSnapshotRefused

# Superset no longer accepts the person's token, or knows no user for it.
SIGN_IN_AGAIN = "Superset did not accept this sign-in; sign in to Superset again."
# Superset refused and its words do not say whether the credential or the resource was the cause, so neither signing in
# again nor asking for roles is known to help, and neither is suggested.
DENIED = "Superset refused this request and did not say why; its log records the reason."
ACCESS_REFUSED = "Superset refused access to something this request reads."
# A build asked of a Superset that does not offer the extension's tools, through which every build writes.
EXTENSION_MISSING = "This Superset does not have the mnemiq extension installed."
# A build asked of a Superset whose extension is older than this mnemiq, and lacks a tool every build calls.
EXTENSION_OUTDATED = "This Superset's mnemiq extension is older than this mnemiq; update the extension in Superset."
# A build route asked with a token minted for asking, which carries none of Superset's write scopes.
NOT_FOR_BUILDING = "This sign-in was made for asking, not building; open the builder from Superset again."


class NotForBuilding(Exception):
    """A build route asked with a token that lacks a scope building needs: one Superset's mint route made for asking
    (`purpose: "ask"`). `needed` is every scope the route needs, for the insufficient-scope challenge (RFC 6750)."""

    def __init__(self, needed: tuple[str, ...]) -> None:
        super().__init__(NOT_FOR_BUILDING)
        self.needed = needed


@dataclass(frozen=True)
class Refused:
    """The response a failure becomes: its HTTP status, the sentence the person reads, and for a token that lacks a
    scope the `WWW-Authenticate` challenge naming what it lacks."""

    status: int
    detail: str
    challenge: str | None = None


def superset_refusal(exc: BaseException) -> Refused | None:
    """The response `exc` becomes on a /v1 route, or None when it is not Superset's or Superset mode's to answer.

    The order matters: each class is read before any class it derives from."""
    if isinstance(exc, SupersetRefusedCaller):
        return Refused(401, SIGN_IN_AGAIN)
    if isinstance(exc, (NotABuilder, SupersetPermissionDenied)):
        return Refused(403, NOT_A_BUILDER)
    if isinstance(exc, SupersetAccessRefused):
        return Refused(403, ACCESS_REFUSED)
    if isinstance(exc, ConnectionNotBound):  # why the connection is not the snapshot's is in `.detail`, for the log
        return Refused(403, exc.message)
    if isinstance(exc, CatalogueRefused):  # what the extension answered is in `.detail`, for the log
        return Refused(503, str(exc))
    if isinstance(exc, SupersetRefusal):  # `SupersetDenied`, and any refusal not read above
        return Refused(403, DENIED)
    if isinstance(exc, SupersetMisconfigured):
        return Refused(503, exc.message)
    if isinstance(exc, GrantsUnreadable):
        return Refused(503, GRANTS_UNREADABLE)
    if isinstance(exc, SupersetSnapshotRefused):  # which rule the snapshot failed is in `.detail`, for the log
        return Refused(503, exc.message)
    if isinstance(exc, (SupersetToolError, SupersetUnavailable)):  # a response too large to send among them
        return Refused(503, str(exc))
    if isinstance(exc, SupersetCredentialMissing):
        return Refused(401, str(exc))
    if isinstance(exc, SupersetReadOnly):
        return Refused(403, str(exc))
    if isinstance(exc, NotForBuilding):
        return Refused(403, NOT_FOR_BUILDING,
                       challenge=f'Bearer error="insufficient_scope", scope="{" ".join(exc.needed)}"')
    if isinstance(exc, ExtensionOutdated):  # which tool was asked for, and Superset's words, are in the log only
        return Refused(503, EXTENSION_OUTDATED)
    if isinstance(exc, ExtensionMissing):
        return Refused(503, EXTENSION_MISSING)
    if isinstance(exc, BuildStoreMissing):
        return Refused(503, STORE_MISSING)
    return None

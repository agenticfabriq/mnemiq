"""The failures of a deployment's setup, as a server tells them apart from every other failure: a manifest it cannot
read, no snapshot yet, an extension missing under MNEMIQ_LOCAL_ONLY, a mode or profile that names nothing, a source it
cannot attach or connect a driver for. The operator repairs each without a restart, so a server answers through them
(MCP tells each call what to do; `serve --http` starts without its runtime and builds it later) rather than stopping.

A module of its own, binding no function of the engine's: importing it when a server starts never fixes a name the
server reads later (`build_runtime`) to whatever it was bound to then.
"""
from __future__ import annotations

from mnemiq.adapters.federated import UnfederatableSource
from mnemiq.adapters.oracle import DriverMissing
from mnemiq.adapters.resolve import SourceUnconfigured
from mnemiq.adapters.scoped import TablesNotFound
from mnemiq.agent.route import UnknownMode
from mnemiq.config import ManifestError
from mnemiq.duckdb_extensions import ExtensionNotInstalled, ExtensionsNotReady
from mnemiq.profiles import UnknownProfile
from mnemiq.runtime import SnapshotMissing



class RuntimeBuildFailed(RuntimeError):
    """A runtime build's failure told again while a server waits to build it again (`server.app.DeferredRuntime`): the
    kind and words the failure had, and what an MCP client is told for it, `told`. Plain values only, so it holds
    nothing of the build that failed: no frame, no cause, no driver's state."""

    def __init__(self, kind: str, words: str, told: str) -> None:
        super().__init__(f"{kind}: {words}")
        self.kind, self.words, self.told = kind, words, told


SETUP_FAILURES = (SnapshotMissing, SourceUnconfigured, ExtensionNotInstalled, ExtensionsNotReady,
                  UnknownMode, UnknownProfile, UnfederatableSource, DriverMissing, TablesNotFound, ManifestError,
                  RuntimeBuildFailed)

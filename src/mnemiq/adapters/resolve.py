"""One answer to "which adapter does this source need", for every door that asks.

Three places built an adapter before this module existed -- `build_runtime`, the `enrich` command
and the `refresh`/diff command -- and all three answered the question the same way: construct a
`DuckDBPostgresAdapter` on `settings.pg_dsn`, unconditionally. That is fine while every source is
Postgres and wrong the moment one is not, in two separate ways that were both measured:

  1. **A one-entry manifest was silently discarded.** `Settings.source_specs` honours
     `MNEMIQ_SOURCES_PATH`, and `build_runtime` federates when it yields two or more specs -- but
     the single-source branch never reads `specs[0]`. A manifest naming one SQLite file resolved
     to a spec with `kind="sqlite"`, and the engine then connected to `pg_dsn` and never mentioned
     it. Two sources were honoured; one was not.
  2. **Enrichment could not follow.** Even a correctly dispatched runtime has nothing to plan
     against until `enrich` builds a snapshot, and `enrich` hardcoded the same Postgres adapter.
     Wiring only the runtime would have produced an engine that connects to Oracle and knows
     nothing about it -- a seam wired at one end, which is the failure this codebase keeps
     finding (see **M26**, where an emitter shipped with no caller and a green suite).

So the resolver is the unit, not the Oracle branch. Adding a `kind` in one door and not the others
is how the two bugs above were written in the first place.

**Oracle credentials come from settings, not from `spec.target`.** Postgres carries user and
password inside its DSN because libpq's own connection-string format has slots for them. Oracle's
does not: an Easy Connect descriptor is `host:port/service` and a TNS alias is a name, and neither
has anywhere to put a credential. Inventing an `oracle://user:pw@host/svc` URL to fill the gap
would mean percent-encoding rules that Oracle passwords break constantly -- `#` reads as a URL
fragment and `/` ends the netloc, so a password containing either would parse into a wrong DSN and
a wrong user with no error at all. Each database keeps its own native format, and Oracle's
credentials travel in `MNEMIQ_ORACLE_USER` / `MNEMIQ_ORACLE_PASSWORD`.

`MNEMIQ_ORACLE_CONFIG_DIR` joins them for a `tnsnames.ora` directory -- on-prem alias resolution
and Autonomous mTLS are the same mechanism -- with `MNEMIQ_ORACLE_WALLET_PASSWORD` when the
wallet's PEM is encrypted, which an Autonomous wallet's is.

The consequence, stated rather than hidden: **v1 supports one Oracle source**, because one set of
env vars can only describe one. A second would need per-source credential references, which is a
manifest-format change and not a v1 requirement.
"""

from __future__ import annotations

from mnemiq.adapters.duckdb import DuckDBAdapter, ReservedSchema, UnparseableDSN
from mnemiq.adapters.duckdb_file import MacroNamedAsDuckDBs
from mnemiq.adapters.oracle import OracleAdapter
from mnemiq.config import Settings, SourceSpec
from mnemiq.duckdb_extensions import SOURCE_EXTENSIONS
from mnemiq.superset.settings import refuse_a_direct_source

# The kinds a source may declare. `federated.py` supports a SUBSET of these -- see `FEDERABLE`.
KINDS = ("postgres", "sqlite", "duckdb", "oracle")

# DuckDB ships ATTACH scanners for PostgreSQL, MySQL and SQLite, and reads its own format. It has
# no Oracle scanner, so an Oracle source cannot join a federated query in v1. That is a refusal,
# not a silent omission: `FederatedAdapter` used to raise a bare `KeyError('oracle')` from an
# extension-table lookup, which tells an operator nothing about why their manifest is impossible.
FEDERABLE = ("postgres", "sqlite")

# The env var that configures a source of this kind when there is no manifest. Only Postgres has
# one: `Settings.source_specs` synthesizes its single legacy spec from `pg_dsn`, so an unconfigured
# engine yields a spec with an EMPTY target rather than no spec at all, and the operator needs the
# variable's name to act on the error. Naming only the source id -- which is `acme` by default and
# was never chosen by anyone -- tells them nothing they can do.
_TARGET_ENV = {"postgres": "MNEMIQ_PG_DSN"}

_ATTACH = {
    # kind -> (ATTACH type, DuckDB extension, default schema, fk lookup via postgres catalog)
    "postgres": ("POSTGRES", SOURCE_EXTENSIONS["postgres"], "public", True),
    "sqlite": ("SQLITE", SOURCE_EXTENSIONS["sqlite"], "main", False),
    "duckdb": ("DUCKDB", "", "main", False),
}


class UnknownSourceKind(ValueError):
    """A source declares a `kind` no adapter implements."""


class SourceUnconfigured(RuntimeError):
    """A source is declared but something it needs to connect is missing.

    Deliberately NOT a subclass of `runtime.SnapshotMissing`: that would make this module import
    `runtime`, which imports this one. `build_runtime` translates it at the call site instead, so
    the established `SnapshotMissing` contract for a missing source survives unchanged.
    """


def adapter_for(spec: SourceSpec, settings: Settings | None = None, *, read_only: bool = True,
                statement_timeout_s: float | None = None):
    """The adapter for one source, seen through its manifest `tables` list when it has one (M110):
    every caller -- enrich, refresh, the runtime -- then reads the same catalogue.

    `statement_timeout_s` bounds every statement on a Postgres source SERVER-side (M152), which
    is the only bound that stops it: the serving runtime passes its execution timeout -- writes
    on that adapter included -- and enrich and refresh pass their statement time limit
    (`enrich_statement_timeout_s`; none when it is 0). A source whose own limit is tighter keeps it.

    Refused in Superset mode, which opens no source connection of its own."""
    refuse_a_direct_source(settings)
    adapter = _adapter_for(spec, settings, read_only=read_only,
                           statement_timeout_s=statement_timeout_s)
    if spec.tables:
        from mnemiq.adapters.scoped import TableScopedAdapter

        return TableScopedAdapter(adapter, spec.tables, spec.id)
    return adapter


def _adapter_for(spec: SourceSpec, settings: Settings | None = None, *, read_only: bool = True,
                 statement_timeout_s: float | None = None):
    """The adapter for one source. `settings` is required only for Oracle's credentials.

    `read_only` is threaded through to every adapter rather than defaulted per-kind, because a
    per-kind default is a place for one adapter to disagree with the rest about what the switch
    means. **M3** is what happened when `settings.write_enabled` reached only the adapter and no
    decider ever saw it: the DATABASE was the sole control, so a disabled write was still approved
    and executed, and the refusal was raw driver text rather than a governed decision.
    """
    if spec.kind not in KINDS:
        raise UnknownSourceKind(
            f"source {spec.id!r} declares kind={spec.kind!r}; known kinds: {', '.join(KINDS)}"
        )
    if not spec.target:
        env = _TARGET_ENV.get(spec.kind)
        raise SourceUnconfigured(
            f"source {spec.id!r} (kind={spec.kind}) has no target"
            + (f" -- set {env}" if env else "")
            + ", or give it one in the manifest at MNEMIQ_SOURCES_PATH"
        )

    if spec.kind == "oracle":
        user = (settings.oracle_user if settings else None) or None
        password = (settings.oracle_password if settings else None) or None
        missing = [n for n, v in (("MNEMIQ_ORACLE_USER", user),
                                  ("MNEMIQ_ORACLE_PASSWORD", password)) if not v]
        if missing:
            raise SourceUnconfigured(
                f"source {spec.id!r} is Oracle and needs {' and '.join(missing)} -- an Easy "
                "Connect descriptor carries no credentials, so they are configured separately"
            )
        try:
            return OracleAdapter(
                dsn=spec.target, user=user, password=password,
                schema=spec.schema or None, read_only=read_only,
                config_dir=(settings.oracle_config_dir if settings else None),
                wallet_password=(settings.oracle_wallet_password if settings else None),
                # Pool sizing and both deadlines come from settings so an operator can raise
                # concurrency without a code change. The adapter's own defaults are what a test
                # or a one-off caller gets; these are what a server gets (**M72**).
                **({"pool_max": settings.oracle_pool_max,
                    "acquire_timeout_s": settings.oracle_acquire_timeout_s,
                    "probe_timeout_s": settings.oracle_probe_timeout_s,
                    "read_only_ttl_s": settings.oracle_read_only_ttl_s} if settings else {}))
        except ValueError as exc:
            # The adapter validates its own TLS arguments and cannot raise `SourceUnconfigured`:
            # this module imports IT, so the dependency only runs one way. Translated here so a
            # misconfiguration arrives at `ask`, `write`, `enrich` and `refresh` as the same
            # one-line message every other missing-configuration case produces -- those doors
            # catch `SourceUnconfigured`, and a bare ValueError reached them as a traceback.
            raise SourceUnconfigured(str(exc)) from exc

    attach_type, extension, default_schema, fk_via_postgres = _ATTACH[spec.kind]
    try:
        return _duckdb_adapter(spec, settings, read_only, statement_timeout_s, attach_type,
                               extension, default_schema, fk_via_postgres)
    except (UnparseableDSN, ReservedSchema, MacroNamedAsDuckDBs) as exc:  # one line on every door, no traceback
        raise SourceUnconfigured(f"source {spec.id!r}: {exc}") from exc


def _duckdb_adapter(spec, settings, read_only, statement_timeout_s, attach_type, extension,
                    default_schema, fk_via_postgres):
    return DuckDBAdapter(
        attach_target=spec.target,
        attach_type=attach_type,
        extension=extension,
        catalog=spec.catalog or "src",
        table_schema=spec.schema or default_schema,
        fk_via_postgres=fk_via_postgres,
        read_only=read_only,
        local_only=bool(settings is not None and settings.local_only),
        statement_timeout_s=statement_timeout_s if spec.kind == "postgres" else None,
        pg_pool_max=settings.pg_pool_max if settings is not None else None,
        trust_views=spec.trust_views,
    )


def source_spec(settings: Settings, source_id: str | None = None) -> SourceSpec:
    """The one source a single-source command (`enrich`, `refresh`) operates on.

    Those commands took `settings.pg_dsn` and labelled the result `settings.source_id`, so against
    a multi-source manifest they enriched whatever Postgres was configured and filed it under a
    name that need not have described it. Selecting by id and refusing an ambiguous match is the
    smaller claim and the checkable one; it does NOT enrich every source in a manifest, which
    would be a new behaviour rather than a corrected one.
    """
    specs = settings.source_specs()
    if not specs:
        raise SourceUnconfigured("no sources configured -- set MNEMIQ_PG_DSN or MNEMIQ_SOURCES_PATH")
    if len(specs) == 1:
        return specs[0]
    wanted = source_id or settings.source_id
    match = [s for s in specs if s.id == wanted]
    if len(match) == 1:
        return match[0]
    raise SourceUnconfigured(
        f"{len(specs)} sources are configured and MNEMIQ_SOURCE_ID={wanted!r} "
        f"{'is ambiguous' if match else 'names none of them'}; "
        f"available: {', '.join(sorted(s.id for s in specs))}"
    )

from __future__ import annotations

import pyarrow as pa

from mnemiq.adapters.duckdb import (
    PG_POOL_MAX,
    UNBOUNDED,
    Admission,
    UnparseableDSN,
    admitted_cursor,
    attach_literal,
    attach_postgres,
    duckdb_builtin_functions,
    duckdb_reachable_user_functions,
    duckdb_user_functions,
    execute_bounded,
    execute_rows_bounded,
    unavailable_fault,
)
from mnemiq.config import SourceSpec
from mnemiq.duckdb_extensions import (
    SOURCE_EXTENSIONS,
    connect_duckdb,
    load_extension,
    lock_configuration,
)

_EXT = {"postgres": (SOURCE_EXTENSIONS["postgres"], "POSTGRES"),
        "sqlite": (SOURCE_EXTENSIONS["sqlite"], "SQLITE")}


class UnfederatableSource(ValueError):
    """A source names a kind DuckDB has no ATTACH scanner for, so it cannot be federated."""


class FederatedAdapter:
    """DuckDB as the federated executor: ATTACH every source as its own catalog into ONE
    connection; DuckDB's optimizer pushes predicates/projections into each source scanner and
    performs the cross-source join. Plans are written and executed in duckdb (no transpile).
    Used only when >=2 sources are configured; a single source keeps the DuckDBAdapter path."""

    dialect = "duckdb"
    # Who may run at once (`Admission`): each attached Postgres source's pooled connections; any number otherwise.
    _admission = UNBOUNDED

    def __init__(
        self, specs: list[SourceSpec], read_only: bool = True, *, local_only: bool = False,
        statement_timeout_s: float | None = None, pg_pool_max: int = PG_POOL_MAX,
    ) -> None:
        self.registry: dict[str, str] = {s.catalog: s.schema for s in specs}
        self.catalogs = frozenset(self.registry)
        # Validate the WHOLE manifest before connecting to any of it. Checked inside the attach
        # loop, an unfederatable source in position three would be reported only after two live
        # connections had already been made -- a half-built adapter that then raises. A bare
        # KeyError told an operator nothing either: DuckDB has no ATTACH scanner for Oracle, so
        # say that, and say which source, rather than failing with the name of a lookup table.
        for spec in specs:
            if spec.kind not in _EXT:
                raise UnfederatableSource(
                    f"source {spec.id!r} has kind={spec.kind!r}, which DuckDB cannot ATTACH; "
                    f"federation supports {', '.join(sorted(_EXT))}. Configure it as the only "
                    "source, or reach it through a source DuckDB can attach."
                )
        self._con = connect_duckdb(local_only=local_only)
        loaded: set[str] = set()
        for spec in specs:
            ext, attach_type = _EXT[spec.kind]
            if ext not in loaded:
                load_extension(self._con, ext, local_only=local_only)
                loaded.add(ext)
            clause = f"(TYPE {attach_type}, READ_ONLY)" if read_only else f"(TYPE {attach_type})"
            # Each Postgres catalog bounded server-side, as the single-source path is (M152).
            if attach_type == "POSTGRES":
                try:
                    attach_postgres(self._con, spec.target, spec.catalog, clause,
                                    statement_timeout_s, pg_pool_max)
                except UnparseableDSN as exc:  # name the source, as the single-source door does
                    raise UnparseableDSN(f"source {spec.id!r}: {exc}") from None
            else:
                self._con.execute(f"ATTACH {attach_literal(spec.target)} AS {spec.catalog} {clause}")
        if any(spec.kind == "postgres" for spec in specs):
            # One slot per pooled connection: a call takes one from each Postgres source it reads, each pool this size.
            self._admission = Admission(pg_pool_max, statement_timeout_s)
        # No single USE: every query is catalog-qualified (catalog.schema.table). So nothing sets
        # this connection's own state, and each call's cursor (`statement_cursor`) needs none: it
        # reads the attached catalogs as this connection does.
        lock_configuration(self._con, local_only=local_only)

    # The same three catalogue reads the single-source DuckDB path uses, on the same kind of
    # connection. Without them a federated deployment got `never_asked` and M43's residual fix
    # reached it not at all (M99) -- and the gap was invisible, because federation is DuckDB and
    # every argument written for the DuckDB adapter reads as if it applied here.
    #
    # `reachable` is usually empty in this shape and that is correct rather than a shortcut:
    # every query here is catalog-qualified and nothing issues a `USE`, so an attached source's
    # schema is not on the search path and its macros answer only to a spelled qualification --
    # which `called_names` reads off the rendered statement.
    def user_functions(self) -> list[str]:
        with admitted_cursor(self._con, (), self._admission) as cur:
            return duckdb_user_functions(cur)

    def builtin_functions(self) -> list[str]:
        with admitted_cursor(self._con, (), self._admission) as cur:
            return duckdb_builtin_functions(cur)

    def reachable_user_functions(self) -> list[str]:
        with admitted_cursor(self._con, (), self._admission) as cur:
            return duckdb_reachable_user_functions(cur)

    def list_columns(self) -> list[tuple[str, str, str]]:
        """Every column of every attached source, keyed `catalog.table` as `object_key` keys a
        federated table (M225): the live-column check needs an inventory from the execution source,
        and the federated adapter is that source. Over the one connection, across all attached
        catalogs; DuckDB's information_schema lists generated columns. Restricted to the registry's
        catalogs, so DuckDB's own `system`/`temp` catalogs do not enter the set."""
        with admitted_cursor(self._con, (), self._admission) as cur:
            rows = cur.execute(
                "SELECT table_catalog, table_schema, table_name, column_name, data_type FROM information_schema.columns"
            ).fetchall()
        # Only each catalog's registered schema, the one expansion reads: a same-named table in another
        # schema of the catalog lent its columns to catalog.table (Codex's third review). Matched as
        # DuckDB matches identifiers, without regard to case: a registry naming `PUBLIC` dropped every
        # row DuckDB reports under `public`, which it executes against, and the check failed open
        # (Codex's fifth review).
        registered = {catalog.casefold(): schema.casefold() for catalog, schema in self.registry.items()}
        return [(f"{cat}.{tbl}", col, (typ or "unknown")) for cat, sch, tbl, col, typ in rows
                if registered.get(cat.casefold()) == sch.casefold()]

    def execute(self, sql: str, timeout_s: float | None = None) -> list[tuple]:
        return execute_rows_bounded(self._con, sql, timeout_s, admission=self._admission)

    def execute_arrow(self, sql: str, timeout_s: float | None = None) -> pa.Table:
        return execute_bounded(self._con, sql, timeout_s, admission=self._admission)

    def source_unavailable(self, exc: BaseException) -> bool:
        """The proof seam's question, answered as DuckDB's: one connection runs every source."""
        return unavailable_fault(exc)

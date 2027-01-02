from __future__ import annotations

from collections.abc import Callable, Iterable

import pyarrow as pa

from mnemiq.adapters.base import TableKind, TargetFacts
from mnemiq.adapters.duckdb import (
    postgres_database_name,
    COLUMNS,
    IN_ONE_TRANSACTION,
    OUTSIDE_THE_SOURCE,
    UNBOUNDED,
    Admission,
    UnparseableDSN,
    admitted_cursor,
    attach_type_allowed,
    attach_literal,
    attach_postgres,
    duckdb_builtin_functions,
    duckdb_reachable_user_functions,
    duckdb_user_functions,
    execute_bounded,
    execute_rows_bounded,
    own_lock_waits,
    pg_pool_max_for,
    postgres_target_facts,
    unavailable_fault,
)
from mnemiq.adapters.call_locks import keep_functions
from mnemiq.config import SourceSpec
from mnemiq.duckdb_extensions import (
    SOURCE_EXTENSIONS,
    connect_duckdb,
    external_access_off,
    load_extension,
    lock_configuration,
)
from mnemiq.sql.quoting import identifier


def _identifier(name: str) -> str:
    """`name`, a configured catalog or schema, as a DuckDB quoted identifier (`mnemiq.sql.quoting.identifier`): an
    embedded double quote doubled."""
    return identifier(name, "duckdb")


_EXT = {"postgres": (SOURCE_EXTENSIONS["postgres"], "POSTGRES"),
        "sqlite": (SOURCE_EXTENSIONS["sqlite"], "SQLITE")}


class UnfederatableSource(ValueError):
    """A source names a kind DuckDB has no ATTACH scanner for, so it cannot be federated."""


class FederatedAdapter:
    """DuckDB as the federated executor: ATTACH every source as its own catalog into ONE
    connection; DuckDB's optimizer pushes projections into each source scanner (a Postgres source is sent
    no filter: `withhold_filters`) and performs the cross-source join. Plans are written and executed in duckdb (no
    transpile).
    Used only when >=2 sources are configured; a single source keeps the DuckDBAdapter path."""

    dialect = "duckdb"
    # Who may run at once (`Admission`): `pg_pool_max` calls where a Postgres source is attached; any number otherwise.
    _admission = UNBOUNDED
    # Whether each statement is checked before it is sent: where a Postgres source is attached, its projected columns
    # with it (`check_projections`); of SQLite files alone, the views it reads (`_Locks.files_alone`).
    _checked = False

    def __init__(
        self, specs: list[SourceSpec], read_only: bool = True, *, local_only: bool = False,
        statement_timeout_s: float | None = None, pg_pool_max: int | None = None,
    ) -> None:
        self.registry: dict[str, str] = {s.catalog: s.schema for s in specs}
        self.catalogs = frozenset(self.registry)
        # The catalogs attached through DuckDB's PostgreSQL scanner (`target_facts`).
        self._postgres = frozenset(s.catalog for s in specs if s.kind == "postgres")
        self._admission, self._checked = IN_ONE_TRANSACTION, True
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
            # Its ATTACH type one mnemiq attaches by, as the single-source door requires: the loop below sends any but
            # POSTGRES to the plain ATTACH, which a PostgreSQL scanner under another name would reach with pushdown on.
            attach_type_allowed(_EXT[spec.kind][1])
        self._con = connect_duckdb(local_only=local_only)
        try:
            slots = pg_pool_max_for(self._con, pg_pool_max)
            for ext in dict.fromkeys(_EXT[spec.kind][0] for spec in specs):
                load_extension(self._con, ext, local_only=local_only)
            keep_functions(self._con)
            for spec in specs:
                _, attach_type = _EXT[spec.kind]
                clause = f"(TYPE {attach_type}, READ_ONLY)" if read_only else f"(TYPE {attach_type})"
                # Each Postgres catalog bounded server-side, as the single-source path is (M152).
                if attach_type == "POSTGRES":
                    try:
                        attach_postgres(self._con, spec.target, spec.catalog, clause,
                                        statement_timeout_s, slots)
                    except UnparseableDSN as exc:  # name the source, as the single-source door does
                        raise UnparseableDSN(f"source {spec.id!r}: {exc}") from None
                else:
                    self._con.execute(f"ATTACH {attach_literal(spec.target)} AS {spec.catalog} {clause}")
            if any(spec.kind == "postgres" for spec in specs):
                # One slot per call, each Postgres source's pool this size: a call holds one connection of each it reads.
                self._admission = Admission(slots, statement_timeout_s)
            # No single USE: every query is catalog-qualified (catalog.schema.table). So nothing sets
            # this connection's own state, and each call's cursor (`statement_cursor`) needs none: it
            # reads the attached catalogs as this connection does.
            external_access_off(self._con)
            lock_configuration(self._con, local_only=local_only)
        except BaseException:
            # Closed here: a source attached before a later step failed would stay attached while the failure is held.
            self._con.close()
            raise

    def close(self) -> None:
        """Closes its DuckDB connection, and with it the source it attached: a runtime whose build failed after this
        adapter opened closes it (`runtime.build_runtime`), as does a sweep or an eval done with it."""
        self._con.close()

    def database_name(self, catalog: str) -> str | None:
        """What the PostgreSQL database attached as `catalog` calls itself; None for a file."""
        if catalog not in self._postgres:
            return None
        with admitted_cursor(self._con, own_lock_waits(self._con, [catalog]), self._admission) as cur:
            return postgres_database_name(cur, catalog)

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
        with admitted_cursor(self._con, own_lock_waits(self._con), self._admission) as cur:
            return duckdb_user_functions(cur)

    def builtin_functions(self) -> list[str]:
        with admitted_cursor(self._con, own_lock_waits(self._con), self._admission) as cur:
            return duckdb_builtin_functions(cur)

    def reachable_user_functions(self) -> list[str]:
        with admitted_cursor(self._con, own_lock_waits(self._con), self._admission) as cur:
            return duckdb_reachable_user_functions(cur)

    def list_columns(self) -> list[tuple[str, str, str]]:
        """Every column of every attached source, keyed `catalog.table` as `object_key` keys a
        federated table (M225): the live-column check needs an inventory from the execution source,
        and the federated adapter is that source. Over the one connection, across all attached
        catalogs; DuckDB's catalogue (`COLUMNS`) lists generated columns. Restricted to the registry's
        catalogs, so DuckDB's own `system`/`temp` catalogs do not enter the set."""
        with admitted_cursor(self._con, own_lock_waits(self._con), self._admission) as cur:
            rows = cur.execute(
                f"SELECT database_name, schema_name, table_name, column_name, data_type FROM {COLUMNS}"
            ).fetchall()
        # Only each catalog's registered schema, the one expansion reads: a same-named table in another
        # schema of the catalog lent its columns to catalog.table (Codex's third review). Matched as
        # DuckDB matches identifiers, without regard to case: a registry naming `PUBLIC` dropped every
        # row DuckDB reports under `public`, which it executes against, and the check failed open
        # (Codex's fifth review).
        registered = {catalog.casefold(): schema.casefold() for catalog, schema in self.registry.items()}
        return [(f"{cat}.{tbl}", col, (typ or "unknown")) for cat, sch, tbl, col, typ in rows
                if registered.get(cat.casefold()) == sch.casefold()]

    def table_columns(self, name: str) -> list[tuple[str, str, str]]:
        """The rows `list_columns` holds for each table, in any attached catalog's registered schema, whose name (the
        part after `catalog.`) equals `name` without regard to case: one table's columns, the name a predicate of the
        query, for a caller that makes the exact match itself (`guard.live_written_columns`)."""
        with admitted_cursor(self._con, own_lock_waits(self._con), self._admission) as cur:
            rows = cur.execute(
                f"SELECT database_name, schema_name, table_name, column_name, data_type FROM {COLUMNS} "
                "WHERE system.main.lower(table_name) = system.main.lower(?)", [name]
            ).fetchall()
        registered = {catalog.casefold(): schema.casefold() for catalog, schema in self.registry.items()}
        return [(f"{cat}.{tbl}", col, (typ or "unknown")) for cat, sch, tbl, col, typ in rows
                if registered.get(cat.casefold()) == sch.casefold()]

    def execute(self, sql: str, timeout_s: float | None = None) -> list[tuple]:
        return execute_rows_bounded(self._con, sql, timeout_s, admission=self._admission, checked=self._checked)

    def target_facts(self, tables: Iterable[str]) -> dict[str, TargetFacts]:
        """What each of `tables`, keyed `catalog.table` as this federation's snapshot keys them, is for a write through
        it (`mnemiq.sql.write_targets`), read from the source when asked: a PostgreSQL catalog's table in the schema the
        registry names (`postgres_target_facts`); a SQLite catalog's as `DuckDBAdapter.target_facts` answers one. A key
        naming no catalog this federation attaches, or a table its source does not report, is absent. Raises where a
        source cannot be read."""
        answers: dict[str, TargetFacts] = {}
        asked: dict[str, dict[str, str]] = {}  # catalog -> table -> key
        for key in dict.fromkeys(tables):
            catalog, dot, table = key.partition(".")
            if not dot or catalog not in self.registry:
                continue
            if catalog in self._postgres:
                asked.setdefault(catalog, {})[table] = key
            else:
                answers[key] = TargetFacts(kind=TableKind.ORDINARY)
        if asked:
            with admitted_cursor(self._con, own_lock_waits(self._con, asked), self._admission) as cur:
                for catalog, keys in sorted(asked.items()):
                    found = postgres_target_facts(cur, catalog, self.registry[catalog], list(keys))
                    answers.update({keys[table]: kind for table, kind in found.items()})
        return answers

    def execute_write(self, sql: str, catalogs: Iterable[str], timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> list[tuple]:
        """A write, `sql`, reading and writing `catalogs` as it is sent (`ApprovedWrite.catalogs`, spelled as this
        federation's registry spells them), run after a setup that takes a connection to each, a `USE` of each: a source
        the write cannot reach is found there, before the write is sent, and raised as `SourceNotReached`
        (`admitted_cursor`), so the write is answered as not sent. The setup then resets the search path, which
        returns the call to the catalog, schema and empty search path it started with; the call's transaction keeps the
        connections it took. A federated statement names every table with its catalog and schema, so no `USE` binds a
        name in it differently, and a context function reads what it reads without the setup. A catalog this
        federation does not attach is refused before anything is sent. The types of the table written are compared with
        those DuckDB recorded in the PostgreSQL ones of `catalogs`, and no other source is asked of it."""
        taken = sorted(set(catalogs))
        unknown = [catalog for catalog in taken if catalog not in self.registry]
        if unknown:
            raise LookupError(f"the write names catalogs this federation does not attach: {', '.join(unknown)}")
        setup = (*own_lock_waits(self._con, taken),
                 *(f"USE {_identifier(catalog)}.{_identifier(self.registry[catalog])}" for catalog in taken))
        return execute_rows_bounded(self._con, sql, timeout_s, (*setup, OUTSIDE_THE_SOURCE) if setup else (),
                                    admission=self._admission, before_send=before_send, checked=self._checked,
                                    targets=[catalog for catalog in taken if catalog in self._postgres])

    def execute_arrow(self, sql: str, timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> pa.Table:
        return execute_bounded(self._con, sql, timeout_s, admission=self._admission, before_send=before_send,
                               checked=self._checked)

    def source_unavailable(self, exc: BaseException) -> bool:
        """The proof seam's question, answered as DuckDB's: one connection runs every source."""
        return unavailable_fault(exc)

"""Statements run through Superset's `execute_sql` MCP tool, as a source adapter the query runner and the proof seam
use as they use any other.

Every statement runs as the person whose token the client carries, so Superset's permissions and row rules decide what
it reads. Every statement is sent with each table it reads named as Superset names it (`names.for_superset`), which
Superset's access check and row rules match on. For a data statement the adapter sends the database, the schema, the
statement and a time limit, and nothing else: no `limit`, which Superset would put in place of the statement's own
LIMIT, except to ask again, below that LIMIT, for an answer refused as larger than one response (`execute_answer`); no
`template_params`; and, on the ask path, nothing that asks Superset to skip its result cache, which keys a result on
the statement after its row rules are applied and is consulted only once access is checked. The adapter enrichment
reads through is built to send `force_refresh` with every statement instead, since a re-enrich is meant to read the
source as it is now.

The source's catalogue is read the same way, from Postgres's `pg_catalog` (`mnemiq.superset.pg_catalog`), each part of
it once per adapter, and each statement with `force_refresh`, so Superset runs it afresh rather than answer from its
result cache. On Oracle the function inventory and the virtual columns, the parts a request reads, are read through the
extension's `catalogue_read` instead (`mnemiq.superset.oracle_catalogue`), the inventory for the names each statement
calls, each part once per adapter, on Oracle's data dictionary as the person, and never through `execute_sql`, whose
access check refuses the dictionary to a person granted datasets rather than the database.

A statement is sent only as Superset would run it (`mnemiq.superset.executed`), on either engine: before anything
reaches `execute_sql` the adapter asks the extension's `tables_read` which tables Superset's own access check reads in
the statement and how Superset would run it were a row rule to apply to each, and checks that answer; only then has
Superset dry-run the statement with the same options the call carries, and holds it to the extension's `table_rules`
answers of the request (below) on whether a row rule applies to the caller on each table it reads; and it makes the
call only when every table mnemiq reads is one Superset reads (`executed.check_tables_read`) and what Superset would
run is the statement sent, each such table under its rule (`executed.check_executed`). So a statement Superset reads
apart from mnemiq is never sent, whichever way they part: a table mnemiq reads that is not among the tables Superset
reads, or a table Superset reads where mnemiq reads none. That needs extension 0.3.0: a Superset without those tools
ends the request (`ExtensionMissing`), and one that does not answer them is Superset not answering. The one exception
is a read of PostgreSQL's catalogue, a fixed statement of mnemiq's own, which is held instead to how Superset ran it
(`_catalogue_rows`); on Oracle the catalogue is read through the extension.

On both, each table read on which a row rule applies to the caller, or where mnemiq cannot tell whether one does, is
sent read through a derived table ending in OFFSET 0 (ROWNUM > 0 on Oracle), `mnemiq.superset.fence`; a read with no
rule is sent as it was. Whether one applies is the extension's `table_rules`, asked once in a request for each table
its statements read (one call for each schema a statement's new tables are in) and answered from then on, the same
answers each statement is held to, so a rule added during a request puts its table in a derived table from the next
request on, on either engine; an extension that does not answer it is mnemiq not able to tell, every table read is
fenced, and a statement is sent only where Superset would put each one under a rule. Where a read is fenced, the
statement's error, should Superset answer it with one, is given its class only (`_class_only`): the whole text goes to
the operator's log and no further. A statement that fails reading a table the request was told no rule applies to asks
`table_rules` afresh for that table first (`_ruled_now`): a rule added since, or an answer mnemiq cannot read, gives
the error its class only too.

On Oracle the adapter a request runs on (`superset_executor`) is built `held`: its client, the one every statement and
every tool of the request is called through, calls nothing but the extension's `session_binding` until the runtime
marks the adapter bound (`mark_bound`), once Superset's session for the person whose token it carries was shown to run
their statements as the snapshot's schema (`Runtime.bound`). A call asked before that is refused before it is made, as
a refusal the request ends as.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from functools import cached_property

import pyarrow as pa
import sqlglot
from sqlglot import exp

from mnemiq.adapters.base import QueryCancelled, QueryTimedOut
from mnemiq.adapters.oracle import code_unavailable
from mnemiq.enrichment.profiling import _UNAGGREGATABLE
from mnemiq.sql.marks import parse_one
from mnemiq.superset.client import (
    SupersetCallTimedOut,
    checked_while_preparing,
    SupersetDenied,
    SupersetMcp,
    SupersetPermissionDenied,
    SupersetRefusal,
    SupersetRefusedCaller,
    SupersetResponseTooLarge,
    SupersetUnavailable,
)
from mnemiq.execute.cut import mark_sent
from mnemiq.execute.runner import StatementWithheld, takes_before_send
from mnemiq.sql.guard import MAX_ROWS
from mnemiq.superset.binding import ConnectionNotBound
from mnemiq.superset.executed import (
    check_executed, check_tables_read, check_unruled, executed_sql, physical_reads, rule_key)
from mnemiq.superset.extension import (
    PRESENCE_PROBE,
    TOOL_PREFIX,
    ExtensionMissing,
    CatalogueRefused,
    TablesRead,
    catalogue_read,
    require_table_rules,
    require_tables_read,
    table_rules_apply,
    tables_read,
)
from mnemiq.superset.payload import (
    ResultAsSent,
    ResultCut,
    SupersetQueryFailed,
    check_execute_response,
    read_execute_as_sent,
    read_execute_prefix,
    read_execute_response,
    table_from_payload,
)
from mnemiq.redact import policy_safe_detail
from mnemiq.superset.fence import fence
from mnemiq.superset.names import RefusedStatement, UnreadableStatement, for_superset, stored_name
from mnemiq.superset.oracle_catalogue import OracleCatalogue
from mnemiq.superset.pg_catalog import PostgresCatalogue
from mnemiq.superset.settings import superset_dialect

logger = logging.getLogger(__name__)

# `execute_sql` renders every statement as a Jinja template before it checks access and runs it, so a statement holding
# one of these markers could run as something other than the statement mnemiq proved. Such a statement is never sent.
JINJA_DELIMITERS = ("{{", "{%", "{#")

# The whole seconds `ExecuteSqlRequest.timeout` accepts (`superset/mcp_service/sql_lab/schemas.py`).
_SUPERSET_TIMEOUT_RANGE = (1, 300)

# How much longer the transport waits than the time limit sent to Superset. Superset answers `timed_out` for a
# statement past that limit, which the runner reads as the statement's cost for the model to make cheaper. Its limit
# takes effect only once the database call returns, though, so a statement can still be running when the transport
# gives up; that is read as the time limit too (`SupersetCallTimedOut`), never as Superset being unavailable, which
# would end the turn telling the person to try again.
TRANSPORT_MARGIN_S = 15.0

# Oracle's refusal of a name that stands for two columns: what `SELECT *` over a subquery whose result holds two columns
# of one name raises, though Oracle runs the statement itself (`SupersetSqlAdapter.validate`). Read from the error's own
# code, as Superset sends it ("oracle error: ORA-00918: ..."), or as its class only gives it (`_class_only`), never from
# a code a literal quotes: an answer worded otherwise keeps the first probe's refusal.
_TWO_OF_ONE_NAME = re.compile(r"^(?:\w+ error: ORA-00918:|Error class: ORA-00918\.)")
# How Superset begins the text of a statement the database refused: the engine's name, then ` error: ` and the
# database's own message (`execute_sql`'s `error`).
_ENGINE_SAYS = re.compile(r"^\w+ error: ")
# An Oracle error's class, where Superset's text (once `_ENGINE_SAYS` is taken off) begins with it, or with the
# driver's exception type and then it, as rc2 writes a connection's failure: `(oracledb.exceptions.DatabaseError)
# DPY-4011: ...`. That prefix and no other.
_ORACLE_CODE_FIRST = re.compile(r"(?:\(oracledb\.exceptions\.[A-Za-z]+\) )?((?:ORA|DPY)-\d{4,5})\b")
# What the model is given of a statement's error where a read was fenced and the error has no class mnemiq reads.
_NOT_SHOWN = "The source's message is not shown."

# What a result too large to send reads as. Superset's MCP service sends a result past its response size cut, where
# dropping rows brings it under that size, and otherwise sends an error in its place (`_handle_oversized_response` in
# `superset/mcp_service/middleware.py`). Either way the rows are not all there: every read but an answer's raises
# `ResultCut`, the statement's to make smaller, and an answer's is its first rows, said so (`execute_answer`).
_TOO_LARGE_TO_SEND = ("Superset would not send this result, which is larger than its response size allows; aggregate, "
                      "or select fewer rows or columns.")

# What a refusal of a result too large to send says of its size: `Response too large: <N> bytes (limit: <M>)`
# (`superset/mcp_service/middleware.py`). An answer asked again is sized from it.
_REFUSED_SIZE = re.compile(r"Response too large: ([\d,]+) bytes \(limit: ([\d,]+)\)")
# How many times an answer refused as too large is asked again for fewer rows, each sized from the latest refusal, and
# the share of the limit each aims for. rc2's answer carries its rows twice (`rows` and `statements`), so a size read
# off a refusal already counts both.
_RE_ASKS = 3
_AIM = 0.8

# The refusals that end a request wherever they are met: of the caller, of the caller's roles, and one Superset does not
# explain. Each stays the same for every later call the request makes, so no rewrite or retry can help. Superset's
# refusal of a table is not among them: it is the model's to repair.
TERMINAL_REFUSALS = (SupersetRefusedCaller, SupersetPermissionDenied, SupersetDenied)

# The column types `count(DISTINCT ...)` and `GROUP BY` refuse, by the dialect of the database behind Superset, as its
# catalogue names them, upper-cased as profiling compares them (`SupersetSqlAdapter.unaggregatable_types`).
# PostgreSQL's have no equality operator, and are spelled as `format_type` names them. Oracle's are profiling's own
# table for Oracle (`profiling._UNAGGREGATABLE`), one list whichever adapter reads an Oracle source: its large objects,
# LONG and LONG RAW, VECTOR, XMLTYPE and the row ids.
_POSTGRES_UNAGGREGATABLE = frozenset({"JSON", "XML", "POINT", "LINE", "LSEG", "BOX", "PATH", "POLYGON", "CIRCLE"})
_ORACLE_UNAGGREGATABLE = _UNAGGREGATABLE["oracle"]

# The one tool a held adapter's client calls before the runtime marks it bound: the binding's own check; and, with
# exactly its own request, the extension's presence probe, which settles whether an extension without the check's
# tool is older or not there.
_BINDING_TOOL = TOOL_PREFIX + "session_binding"
_PRESENCE_PROBE = (TOOL_PREFIX + PRESENCE_PROBE[0], PRESENCE_PROBE[1])


class SupersetSqlAdapter:
    """Runs statements on one Superset database and schema through `client`, each within `timeout_s` unless the
    caller gives its own limit. With `refresh_every_statement`, every statement, data statements included, asks
    Superset to run it rather than answer from its result cache. Its `dialect` is Superset mode's (`superset_dialect`),
    read as the adapter is built, unless the caller names another. On Oracle, a `held` adapter's client calls nothing
    but the extension's `session_binding` until `mark_bound`.

    Each catalogue method reads its part of the catalogue from the database on the first call, never from Superset's
    result cache, and answers every later call with a copy of what it read: `decide` reads the function inventory on
    every decision, and one adapter serves one request, so the inventory is read live once per request; so is whether
    PostgreSQL folds only the ASCII letters of an unquoted name (`folds_names_ascii_only`), where a decision needs it.
    A read that raises is not remembered, and the next call asks again. On Oracle the function inventory, asked for the names a
    statement calls (`resolve_called_functions`), and the virtual columns are read through the extension's
    `catalogue_read` (`OracleCatalogue`), and no table catalogue is read."""

    def __init__(self, client: SupersetMcp, *, database_id: int, schema: str, dialect: str | None = None,
                 timeout_s: float = 30.0, refresh_every_statement: bool = False, held: bool = False) -> None:
        self.dialect = superset_dialect() if dialect is None else dialect
        self._database_id = database_id
        self._schema = schema
        self._timeout_s = timeout_s
        self._refresh_every_statement = refresh_every_statement
        self._terminal_refusal: SupersetRefusal | ExtensionMissing | None = None
        self._bound_to: tuple[int, str, str] | None = None
        # Whether a row rule applies to the caller on each table, by its schema and its name as Superset shows them, as
        # the extension's `table_rules` answered in the request this adapter serves, None where mnemiq could not tell:
        # every statement of the request is fenced, and held, by these answers, and asks only for a table none was
        # asked for (`_table_rules`). The `table_rules` method asks again for a table answered None.
        self._rules: dict[tuple[str, str], bool | None] = {}
        # Whether Superset was shown to offer `table_rules` in this request (`require_table_rules`), asked once.
        self._rules_offered = False
        # Each catalog the extension's `tables_read` has qualified a table by in this request (`catalogs_read`).
        self._catalogs_read: set[str | None] = set()
        self.client = _HeldClient(client, self) if held else client

    @property
    def catalogs_read(self) -> frozenset[str | None]:
        """Each catalog the extension's `tables_read` has answered a table of this request's statements in, None for
        one it answered with none; empty until it has answered a table. On PostgreSQL a table a statement names no
        catalog of is in the database's own, whose name a grant probe's parts are sized from
        (`grants._probe_parts`)."""
        return frozenset(self._catalogs_read)

    @property
    def bound_to(self) -> tuple[int, str, str] | None:
        """What the runtime last showed this adapter's person bound to, in the request it serves: the database, service
        and schema asked (`Runtime.bound`), or None while it holds."""
        return self._bound_to

    def mark_bound(self, to: tuple[int, str, str] | None) -> None:
        """Release a `held` adapter's calls, with `to` the database, service and schema Superset's session for the
        person whose token it carries was shown bound to for the one request this adapter serves (`Runtime.bound`);
        None holds them again. Called there and nowhere else."""
        self._bound_to = to

    @property
    def terminal_refusal(self) -> SupersetRefusal | ExtensionMissing | None:
        """The refusal the request this adapter serves ends as, or None: of the `TERMINAL_REFUSALS` any statement it
        sent was refused with, a Superset without the extension's `table_rules` or `tables_read` (`ExtensionMissing`),
        and on Oracle a call asked of a held adapter (`ConnectionNotBound`), a refusal of the caller if there was one,
        else the first.

        The query runner reads each of them as a source that did not answer, the proof seam as one it could not ask,
        and the function inventory as one it could not read, so the refusal's own kind survives only here. Each stays
        the same for every later call the request makes, so the request ends as that refusal rather than as an outage
        to try again. A refusal of the caller outranks the others, since signing in again is the one thing the person
        can do that might help. One adapter serves one request, so what it remembers is never another person's."""
        return self._terminal_refusal

    @property
    def resolves_qualified_calls(self) -> bool:
        """Whether the per-name answer (`resolve_called_functions`) also answers for calls carrying a qualifier,
        placing each at a user's code, at none, or at nowhere it can follow: on Oracle (`OracleCatalogue`); never asked
        elsewhere."""
        return self.dialect == "oracle"

    @property
    def binder_prefers_builtins(self) -> bool:
        """Whether the database resolves a builtin before a schema function of the same name, so no call can reach a
        user function under a builtin's name: Oracle's does, as direct mode measured (`OracleAdapter`); on PostgreSQL
        False, the conservative answer the function inventory takes where an adapter says nothing."""
        return self.dialect == "oracle"

    @property
    def unaggregatable_types(self) -> frozenset[str]:
        """The column types this adapter's database cannot aggregate, by the adapter's dialect: on Oracle profiling's
        own for Oracle, PostgreSQL's otherwise. Profiling reads them in place of its own table by dialect, so a direct
        PostgreSQL adapter, which declares the same dialect and none of these, profiles as it always has."""
        return _ORACLE_UNAGGREGATABLE if self.dialect == "oracle" else _POSTGRES_UNAGGREGATABLE

    @property
    def database_id(self) -> int:
        """The Superset database every statement runs on."""
        return self._database_id

    @property
    def schema(self) -> str:
        """The schema every statement runs in, as Superset names it and its datasets record it: as stored on
        PostgreSQL, and on Oracle in SQLAlchemy's spelling (`shop` for a stored SHOP, `names.superset_name`)."""
        return self._schema

    def execute_arrow(self, sql: str, timeout_s: float | None = None, *,
                      before_send: Callable[[], None] | None = None) -> pa.Table:
        """`sql`'s result. Raises `ResultCut` when Superset cut the result to size or would not send it at all.
        `before_send` runs right before the statement is sent, after the checks that precede it (`_execute_sql`)."""
        return self._result(sql, timeout_s, before_send=before_send)

    def execute_arrow_afresh(self, sql: str, timeout_s: float | None = None) -> pa.Table:
        """`sql`'s result as the database answers it now: Superset is asked to run it (`force_refresh`) rather than
        answer from its result cache, as the plan check's reads of a filter's value need. Raises as `execute_arrow`."""
        return self._result(sql, timeout_s, force_refresh=True)

    def execute_answer(self, sql: str, timeout_s: float | None = None, *,
                       before_send: Callable[[], None] | None = None) -> pa.Table:
        """`sql`'s result as an answer: whole, or, when it is larger than Superset's MCP service sends in one response,
        its first rows, marked with how many (`mark_sent`), for the answer to say it stops there. Superset cuts such an
        answer to the rows that fit, or refuses it when no cut fits. A refused answer is asked again with
        `execute_sql`'s `limit`, which Superset puts in place of the statement's own LIMIT (Oracle's FETCH FIRST): each
        ask is sized from the latest refusal, below the last and below the statement's own outer row limit
        (`_outer_limit`), so a re-ask never answers more than the statement asks. A refusal that repeats the last one's
        size says the limit did not bind, the result holding fewer rows than were asked: one row is asked for, and the
        next ask is sized from it. Up to `_RE_ASKS` asks again; one still refused, a single row refused, an answer cut
        to no rows, or a statement whose row limit cannot be read raises `ResultCut`, as `execute_arrow` does for any
        answer too large.

        Only for the answer to a question, and its reruns: every other read (a check, a catalogue page, a plan's
        probe) compares or decides on all of a result, and reads it with `execute_arrow`, which a cut result never
        reaches."""
        bound = _outer_limit(sql, self.dialect)
        limit: int | None = None  # the rows asked for; None, the statement as written
        refused_at: int | None = None  # the size of the last refusal
        allowed = 0
        probing = False
        measured: pa.Table | None = None  # the one row measured, the answer's first: kept should a later ask be refused
        refused_limit = bound  # the last limit refused, which no later ask reaches
        for asked in range(_RE_ASKS + 1):
            try:
                # Each ask is a statement sent, checked right before it is (`before_send`).
                payload = self._execute_sql(sql, timeout_s, row_limit=limit, before_send=before_send)
            except StatementWithheld:
                if measured is not None:
                    return mark_sent(measured, measured.num_rows)  # the rows already in hand, as a refusal leaves them
                raise
            except SupersetResponseTooLarge as refused:
                sizes = _refused_size(refused)
                if sizes is None or bound is None or asked == _RE_ASKS or limit == 1:
                    if measured is not None:
                        return mark_sent(measured, measured.num_rows)
                    raise ResultCut(_TOO_LARGE_TO_SEND) from refused
                if limit is not None:
                    refused_limit = limit
                sent_bytes, allowed = sizes
                if limit is not None and sent_bytes == refused_at:
                    limit, probing = 1, True
                else:
                    current = bound if limit is None else limit
                    limit = max(1, min(current - 1, math.floor(current * allowed / sent_bytes * _AIM)))
                refused_at = sent_bytes
                continue
            if payload.get("_response_truncated"):
                table = read_execute_prefix(payload)
                if not table.num_rows:
                    raise ResultCut(_TOO_LARGE_TO_SEND)
                return mark_sent(table, table.num_rows)
            table = read_execute_response(payload)
            if probing:
                probing = False
                fit = math.floor(allowed * _AIM / max(1, _payload_size(payload)))
                if fit <= 1 or asked == _RE_ASKS:
                    return mark_sent(table, table.num_rows)
                # Sized from one row, which may be narrower than the rest: kept, and the ask stays below the refused one.
                measured = table
                limit = max(2, min(fit, refused_limit - 1))
                continue
            return mark_sent(table, limit) if limit is not None and table.num_rows >= limit else table
        raise AssertionError("unreachable: the last ask returns or raises")

    def execute(self, sql: str) -> list[tuple]:
        return _tuples(self.execute_arrow(sql))

    def validate(self, sql: str) -> None:
        """The proof the proof seam asks for in place of `EXPLAIN`: the statement as a subquery that returns no rows.
        Superset checks it for access and applies its row rules as it would to the statement itself, and the database
        resolves every table and column in it without returning a row. Raises what the statement would.

        Written in the adapter's dialect: Oracle refuses `AS` before a table alias, so there the alias follows the
        subquery bare. Oracle also refuses `SELECT *` over a subquery whose result holds two columns of one name
        (ORA-00918), as a statement it runs may (`SELECT p.ID, c.ID FROM ...`). Then, and only then, the probe is sent
        again selecting a constant, and its answer decides. Oracle still resolves every table and name of the statement
        for that one (a name the statement itself leaves ambiguous is ORA-00918 again), and checks its grouping and its
        set operations; a column the constant probe does not select may go unchecked for its type, unless the statement
        ends in a row limit, as each statement mnemiq decides does (measured), and the statement's run checks it."""
        body = sql.strip().rstrip(";").rstrip()
        if self.dialect != "oracle":
            read_execute_response(self._execute_sql(f"SELECT * FROM ({body}) AS mnemiq_probe WHERE 1 = 0", None))
            return
        try:
            read_execute_response(self._execute_sql(f"SELECT * FROM ({body}) mnemiq_probe WHERE 1 = 0", None))
        except SupersetQueryFailed as exc:
            if not _TWO_OF_ONE_NAME.search(str(exc)):
                raise
            read_execute_response(self._execute_sql(f"SELECT 1 FROM ({body}) mnemiq_probe WHERE 1 = 0", None))

    def dry_run(self, sql: str) -> None:
        """Have Superset check `sql` and prepare it without running it. A refusal raises what the same refusal raises
        from a run; a dry run Superset accepts returns nothing, whatever its payload carries. The dry run is the one
        every statement is checked by, and a statement mnemiq would not send raises as from a run."""
        check_execute_response(self._execute_sql(sql, None, dry_run=True))

    def confirm_sent(self, sent: str, *, before_call: Callable[[], None] | None = None) -> None:
        """Return when Superset would run `sent`, a statement as `names.for_superset` writes it, as mnemiq reads it,
        each table under the row rules that may apply to the caller, checked as every statement the adapter sends is
        (`_as_superset_runs`: the extension's `tables_read`, then Superset's dry run), and no real call made: the door
        for SQL that Superset keeps and runs later, a virtual dataset's, on either engine. Raises `RefusedStatement`
        where mnemiq would not send it, and what Superset's own refusal of the dry run raises from a run. `before_call`
        runs once before the first call."""
        try:
            _refuse_template_markers(sent)  # as every statement the adapter sends, before any call
        except SupersetQueryFailed as exc:
            raise RefusedStatement(str(exc)) from exc
        if before_call is not None:
            before_call()
        timeout = _superset_timeout(self._timeout_s)
        self._as_superset_runs(sent, {"database_id": self._database_id, "sql": sent, "schema": self._schema,
                                      "timeout": timeout}, timeout)

    def confirm_resolves(self, sent: str, *, before_call: Callable[[], None] | None = None) -> None:
        """On Oracle, return when Oracle resolves every name `sent` reads, a statement as `names.for_superset` writes
        it: Superset's dry run (`confirm_sent`) checks how Superset would run it but never sends it to the database,
        so a column Oracle does not show through it (one the table keeps INVISIBLE, read through `SELECT *`) passes
        there. Here it is run as the caller under a filter that keeps no row, `SELECT 1 FROM (<sent>) mnemiq_probe
        WHERE 1 = 0`, checked as every statement the adapter sends is first. Raises `RefusedStatement` where mnemiq
        would not send it, and what a run's failure raises (the error's class only); an error whose class says Oracle
        was not reached (a connection closed or refused, `oracle.code_unavailable`: DPY-4011, ORA-12516 and their
        kind) raises `SupersetUnavailable`, the source not answering, for the caller to ask again later.
        `before_call` runs once before the first call. On PostgreSQL nothing is asked: it keeps no column INVISIBLE,
        and `SELECT *` there gives every column of the table but its system columns (`ctid`, `xmin` and their kind),
        which mnemiq's read of PostgreSQL's catalogue lists for no table; `confirm_sent` holds the SQL to Superset's
        own reading of it, as on Oracle."""
        if self.dialect != "oracle":
            return
        probe = f"SELECT 1 FROM ({sent}) mnemiq_probe WHERE 1 = 0"
        try:
            _refuse_template_markers(probe)
        except SupersetQueryFailed as exc:
            raise RefusedStatement(str(exc)) from exc
        if before_call is not None:
            before_call()
        timeout = _superset_timeout(self._timeout_s)
        request = {"database_id": self._database_id, "sql": probe, "schema": self._schema, "timeout": timeout}
        self._as_superset_runs(probe, request, timeout, withheld=True)
        payload = self._call(request, timeout)
        if payload.get("success") is not True and payload.get("error"):
            said = _ORACLE_CODE_FIRST.match(_ENGINE_SAYS.sub("", str(payload["error"]), count=1))
            if said is not None and code_unavailable(said.group(1)):
                logger.warning("Oracle was not reached for a check of a dataset's SQL: %s", payload["error"])
                raise SupersetUnavailable("Oracle was not reached for a check of a dataset's SQL",
                                          detail=said.group(1))
        read_execute_response(self._class_only(payload, withheld=True, sent=probe))

    def source_unavailable(self, exc: BaseException) -> bool:
        """The proof seam's question: did the source not answer, rather than answer no.

        Superset unreachable, and every refusal of the caller: a token Superset no longer accepts, or roles that do
        not permit the tool, stays refused however the statement is rewritten, so it ends the turn rather than reaching
        the repair loop. A time limit reached and a cancel are unanswered at the proof too, as `QueryCancelled` has
        it; the runner asks for both before it asks this, so there they stay the statement's cost and the cancel.
        Superset's refusal of a table, a result cut to size, a tool error and a statement mnemiq did not send are
        answers, which the model repairs. A Superset without the extension's `table_rules` or `tables_read` is not:
        no rewrite of a statement gets past it."""
        return isinstance(exc, (SupersetUnavailable, SupersetRefusal, QueryTimedOut, QueryCancelled, ExtensionMissing))

    def introspect(self) -> list[str]:
        return list(self._tables)

    def list_columns(self) -> list[tuple[str, str, str]]:
        return list(self._columns)

    def foreign_keys(self) -> list[tuple[str, str, str, str, str]]:
        return list(self._foreign_keys)

    def view_definitions(self) -> list[tuple[str, str, str]]:
        return list(self._views)

    def unsupported_release(self) -> str | None:
        """On PostgreSQL, None where the database runs release 14 or later, else the release in words
        (`PostgresCatalogue.unsupported_release`). Never asked on Oracle, where it raises."""
        if self.dialect == "oracle":
            raise SupersetQueryFailed("the PostgreSQL release a database runs is read only on PostgreSQL")
        return self._unsupported_release

    def user_functions(self) -> list[str]:
        return list(self._user_functions)

    def builtin_functions(self) -> list[str]:
        return list(self._builtin_functions)

    def reachable_user_functions(self) -> list[str]:
        return list(self._reachable_user_functions)

    def unresolvable_aliases(self) -> list[str]:
        """None on PostgreSQL, where nothing is read for it: a name there is a function or it is not. On Oracle the
        whole inventory is not read, and this raises (`OracleCatalogue`): the names a statement calls are asked by
        name instead (`resolve_called_functions`)."""
        return list(self._unresolvable_aliases) if self.dialect == "oracle" else []

    def resolve_called_functions(self, names) -> tuple[list[str], list[str]]:
        """On Oracle, (defined, unresolvable) among `names`, Oracle's own code mnemiq does not allow among the defined
        as `oracle_code` (`CalledFunctions`), the names a statement calls, as the extension's
        `catalogue_read` reads them for these names alone (`OracleCatalogue.resolve_called_functions`): what the
        function inventory asks of an adapter whose binder takes a builtin first (`binder_prefers_builtins`), on every
        decision, instead of the whole inventory. Never asked on PostgreSQL, where it raises."""
        if self.dialect != "oracle":
            raise SupersetQueryFailed("the functions a statement calls are asked by name only on Oracle")
        return self._catalogue.resolve_called_functions(names)

    def virtual_columns(self) -> list[tuple[str, str, str]]:
        return list(self._virtual_columns)

    def unnamed_user_code(self) -> list[str]:
        """On PostgreSQL, the operators in the configured schema or in `pg_catalog`, the casts, domain checks, types and
        operator families this engine does not trust, each in words (`PostgresCatalogue.unnamed_user_code`). Never
        asked on Oracle, where it raises: the whole inventory is not read there, and `user_functions`, asked first,
        raises already."""
        if self.dialect == "oracle":
            raise SupersetQueryFailed(
                "the operators, casts, domain checks, types and operator families a statement runs unnamed are read "
                "only on PostgreSQL")
        return list(self._unnamed_user_code)

    def folds_names_ascii_only(self) -> bool:
        """On PostgreSQL, whether the database folds only the ASCII letters of an unquoted name, read through
        `execute_sql` (`PostgresCatalogue.folds_names_ascii_only`) and kept for the request once read; a read that
        fails is asked again at the next call. A decider reads a PostgreSQL name by the answer
        (`identifiers.read_names_as_the_server`). Never asked on Oracle, where it raises."""
        if self.dialect == "oracle":
            raise SupersetQueryFailed("how a PostgreSQL server folds a name is asked only on PostgreSQL")
        return self._folds_names_ascii_only

    @cached_property
    def _catalogue(self) -> PostgresCatalogue | OracleCatalogue:
        """The catalogue by the adapter's dialect: on Oracle the function inventory and the virtual columns, read
        through the extension's `catalogue_read` (`_catalogue_page`); else Postgres's, through `execute_sql`."""
        if self.dialect == "oracle":
            return OracleCatalogue(self._catalogue_page)
        return PostgresCatalogue(self._catalogue_rows, self._schema, as_sent=self._catalogue_as_sent)

    def _catalogue_page(self, kind: str, after: tuple[str, ...] | None,
                        asked: list | None) -> tuple[list[tuple[str, ...]], bool]:
        """One page of `kind` of the Oracle schema's catalogue (for the synonyms, of the names `asked`; for the
        qualified calls, of the calls `asked`), as the extension's
        `catalogue_read` reads it as the person whose token the client carries, through the adapter's client, so not
        before a held adapter is bound: the schema as Oracle stores it (`stored_name`), as the snapshot's job records
        it. What no retry changes ends the request (`terminal_refusal`), as `_tables_read` keeps it: an extension
        without the tool, or none, a refusal of the caller, a session the tool finds not logged in as the schema, and an
        answer of the tool's that stays the same (`CatalogueRefused`)."""
        try:
            return catalogue_read(self.client, database_id=self._database_id,
                                  schema=stored_name(self._schema, dialect=self.dialect), kind=kind, after=after,
                                  names=asked if kind != "qualified" else None,
                                  calls=asked if kind == "qualified" else None)
        except (*TERMINAL_REFUSALS, ExtensionMissing, ConnectionNotBound, CatalogueRefused) as exc:
            self._remember(exc)
            raise

    def _catalogue_rows(self, sql: str) -> list[tuple]:
        """A catalogue statement's rows as the database has them now. Superset answers a statement it has run before
        from its result cache unless the request says `force_refresh` (`_try_get_cached_result` in
        `superset/sql/execution/executor.py`), for as long as a day by default, and a catalogue statement is the same
        text every time. From the cache, a function created since would read as a builtin and pass the decider unseen,
        and the pages of one read could come from different moments, skipping a row or repeating one.

        A page too large to send raises `ResultCut`, as a page cut to size does, so the catalogue asks for it again
        smaller.

        Taken only whole (`whole`): Superset puts a row rule of a dataset made over a `pg_catalog` table on every
        statement reading that table, a catalogue read too, which then answers with rows missing and nothing in its
        rows to say so (measured with Superset 7.0.0rc2's own rendering: the unnamed-code read answered no row of a
        source holding an untrusted operator under a rule on `pg_operator`). So a read on a table the extension says a
        rule applies to is not sent, and a read that was is taken only where Superset's account of the one statement it
        ran (`statements[].executed_sql`) is the statement sent with no table under a rule, and the rows it delivered
        are every row it reports: the statement's columns, an empty page's included, each row with those alone, and as
        many rows as the counts Superset gives for the result and the statement (`_taken_whole`). Anything else raises
        `SupersetQueryFailed`, and the source answers nothing."""
        return _tuples(self._result(sql, None, force_refresh=True, whole=True))

    def _catalogue_as_sent(self, sql: str) -> ResultAsSent:
        """A catalogue statement's result as Superset sent it, read afresh and taken only whole as `_catalogue_rows`
        reads it (`_taken_whole`), for an answer held to its values and its row count as sent
        (`PostgresCatalogue.folds_names_ascii_only`)."""
        return self._as_sent(sql, None, force_refresh=True, whole=True)

    @cached_property
    def _tables(self) -> tuple[str, ...]:
        return tuple(self._catalogue.tables())

    @cached_property
    def _columns(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(self._catalogue.columns())

    @cached_property
    def _foreign_keys(self) -> tuple[tuple[str, str, str, str, str], ...]:
        return tuple(self._catalogue.foreign_keys())

    @cached_property
    def _views(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(self._catalogue.views())

    @cached_property
    def _unsupported_release(self) -> str | None:
        return self._catalogue.unsupported_release()

    @cached_property
    def _user_functions(self) -> tuple[str, ...]:
        return tuple(self._catalogue.user_functions())

    @cached_property
    def _builtin_functions(self) -> tuple[str, ...]:
        return tuple(self._catalogue.builtin_functions())

    @cached_property
    def _reachable_user_functions(self) -> tuple[str, ...]:
        return tuple(self._catalogue.reachable_user_functions())

    @cached_property
    def _virtual_columns(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(self._catalogue.virtual_columns())

    @cached_property
    def _unnamed_user_code(self) -> tuple[str, ...]:
        return tuple(self._catalogue.unnamed_user_code())

    @cached_property
    def _folds_names_ascii_only(self) -> bool:
        return self._catalogue.folds_names_ascii_only()

    @cached_property
    def _unresolvable_aliases(self) -> tuple[str, ...]:
        return tuple(self._catalogue.unresolvable_aliases())

    def _result(self, sql: str, timeout_s: float | None, *, force_refresh: bool = False,
                whole: bool = False, before_send: Callable[[], None] | None = None) -> pa.Table:
        """The table `sql` returns, read from `execute_sql`'s payload; a result too large to send raises `ResultCut`.
        `whole`: a catalogue read, taken only where no row rule narrowed it (`_catalogue_rows`)."""
        sent = self._as_sent(sql, timeout_s, force_refresh=force_refresh, whole=whole, before_send=before_send)
        return table_from_payload(sent.columns, sent.rows)

    def _as_sent(self, sql: str, timeout_s: float | None, *, force_refresh: bool = False,
                 whole: bool = False, before_send: Callable[[], None] | None = None) -> ResultAsSent:
        """The result `sql` returns, as `execute_sql`'s payload carries it (`read_execute_as_sent`), before any value
        takes its column's type; failing as `_result` fails, and with `whole` taken only whole as `_result` takes it."""
        try:
            payload = self._execute_sql(sql, timeout_s, force_refresh=force_refresh, whole=whole,
                                        before_send=before_send)
        except SupersetResponseTooLarge as exc:
            raise ResultCut(_TOO_LARGE_TO_SEND) from exc
        return read_execute_as_sent(payload)

    def _execute_sql(self, sql: str, timeout_s: float | None, *, dry_run: bool = False,
                     force_refresh: bool = False, row_limit: int | None = None, whole: bool = False,
                     before_send: Callable[[], None] | None = None) -> dict:
        peek = getattr(before_send, "peek", None)

        def ahead() -> None:
            # Read before each of the statement's own calls (each batch of its table rules, its `tables_read`, each
            # offer check and the presence probe that may follow it, and the dry run), recording no send: once the turn
            # withholds the statement, none of them is made, whose failure would read as Superset's. A failed dry run's
            # error is still classed (`_ruled_now`), whose own call is held the same way and, withheld, reads as cannot
            # tell, so the error's class only is passed on; the statement is not sent after it.
            if peek is not None and peek():
                raise StatementWithheld()

        ahead()
        # Every call made while it is prepared reads the same check at its own POST too (`checked_while_preparing`),
        # so a budget that runs out during a call's handshake still withholds it.
        ahead.peek = peek or (lambda: False)
        with checked_while_preparing(ahead if peek is not None else None):
            _refuse_template_markers(sql)
            try:
                # Each table as Superset names it, and sent only when Superset reads the tables mnemiq reads (`names`).
                sql = for_superset(sql)
            except RefusedStatement as exc:
                raise SupersetQueryFailed(str(exc)) from exc
            except UnreadableStatement as exc:
                raise SupersetQueryFailed(f"mnemiq could not read the statement to name its tables as Superset does "
                                          f"({exc}), so it was not sent; send one SELECT") from exc
            # Each table read a row rule may apply to, read through the fence (`mnemiq.superset.fence`): the request's
            # `table_rules` answers, which every statement but a catalogue read is held to as well.
            try:
                rules = self._table_rules(sql, require=not whole, ahead=ahead)
                if whole:
                    _never_under_a_told_rule(sql, rules, dialect=self.dialect)
                # A catalogue read is never fenced: it is sent as written, and taken only where no rule narrowed it.
                ruled = set() if whole else {
                    key for key, (_, _, name) in physical_reads(sql, dialect=self.dialect).items()
                    if name and rules.get(key) is not False}
                sql = fence(sql, dialect=self.dialect,
                            fenced=lambda table: rule_key(table.catalog, table.db, table.name) in ruled)
            except RefusedStatement as exc:
                raise SupersetQueryFailed(str(exc)) from exc
            except UnreadableStatement as exc:
                raise SupersetQueryFailed(f"mnemiq could not read the statement to read each table a row rule may "
                                          f"apply to through a derived table ({exc}), so it was not sent; send one "
                                          f"SELECT") from exc
            # The text Superset renders as a template is the text sent: checked again as it is sent.
            _refuse_template_markers(sql)
            timeout = _superset_timeout(self._timeout_s if timeout_s is None else timeout_s)
            request = {"database_id": self._database_id, "sql": sql, "schema": self._schema, "timeout": timeout}
            if dry_run:
                request["dry_run"] = True
            if row_limit is not None:
                request["limit"] = row_limit  # Superset sets it as the statement's LIMIT, in place
            if force_refresh or self._refresh_every_statement:
                request["force_refresh"] = True
            # Every statement but a catalogue read is sent only as Superset would run it, on either engine; a
            # catalogue read is held instead to how Superset ran it (`_taken_whole`), with no table under a rule.
            if not whole:
                try:
                    checked = self._as_superset_runs(sql, request, timeout, rules=rules, withheld=bool(ruled),
                                                     ahead=ahead)
                except RefusedStatement as exc:
                    raise SupersetQueryFailed(str(exc)) from exc
                if dry_run:
                    return checked  # the dry run asked for is the one the statement was checked by
        # The statement itself, after every check and its dry run (a catalogue read has none): `before_send` is read
        # as it is sent.
        payload = self._call(request, timeout, before_send)
        if whole:
            _taken_whole(sql, payload, dialect=self.dialect)
        return self._class_only(payload, withheld=bool(ruled), sent=sql)

    def _class_only(self, payload: dict, *, withheld: bool, sent: str) -> dict:
        """`payload`, an answer of `execute_sql` for `sent`; when it is an error and `withheld` (a read of the statement
        was fenced), or a table the statement reads that the request was told no rule applies to is now one a rule
        applies to, or one mnemiq cannot tell of (`_ruled_now`), the error's text is its class only: the database's
        class, read at the start of its message as Superset gives it (`ORA-01722` on Oracle; PostgreSQL's message
        begins with none), as `policy_safe_detail` gives the model an error under a policy of mnemiq's own. The whole
        text is logged, for the operator alone."""
        if payload.get("success") is True or not payload.get("error"):
            return payload
        if not withheld and not self._ruled_now(sent):
            return payload
        error = str(payload["error"])
        logger.warning("Superset answered a statement a row rule may apply to with an error; mnemiq passes on its "
                       "class only: %s", error)
        shown = policy_safe_detail(_ENGINE_SAYS.sub("", error, count=1), asked=None, executed="",
                                   dialect=self.dialect)
        return {**payload, "error": shown or _NOT_SHOWN}

    def _ruled_now(self, sent: str) -> bool:
        """Whether a table `sent` reads that the request's answers say no rule applies to (`_rules`, kept for the
        request) is now, asked afresh, one a rule applies to or one mnemiq cannot tell of: so a statement that failed
        under a rule added since its table was asked about gives its error's class only, though it was not fenced. The
        fresh answers replace the kept ones. An answer that cannot be had (Superset not answering, a refusal, or the ask
        withheld for time while the statement is prepared, after a failed dry run) reads as cannot tell."""
        try:
            told_none = {}
            for catalog, schema, name in physical_reads(sent, dialect=self.dialect).values():
                key = (schema or self._schema, name)
                if not catalog and name and self._rules.get(key) is False:
                    told_none.setdefault(key[0], []).append(name)
            for schema, names in told_none.items():
                fresh = table_rules_apply(self.client, database_id=self._database_id, schema=schema, tables=names)
                self._rules.update({(schema, name): applies for name, applies in fresh.items()})
                if any(applies is not False for applies in fresh.values()):
                    return True
        except StatementWithheld:
            # Asked while the statement is prepared (a failed dry run), past the turn's budget: not asked, so cannot
            # tell, and the error is not shown whole.
            logger.warning("mnemiq did not ask afresh whether a row rule applies to a failed statement's tables: the "
                           "time allowed for the question ran out; its error's class only is passed on")
            return True
        except Exception as exc:  # noqa: BLE001 - whatever stops the fresh answer, the error is not shown whole
            logger.warning("mnemiq could not ask afresh whether a row rule applies to a failed statement's tables "
                           "(%s); its error's class only is passed on", type(exc).__name__)
            return True
        return False

    def _call(self, request: dict, timeout: int, before_send: Callable[[], None] | None = None) -> dict:
        """`execute_sql` with `request`, its answer as Superset sent it; `timeout` is the request's time limit.
        `before_send` goes to a client that reads it once its session is open, right before the tool is called, and
        is read right before the call for one that cannot."""
        try:
            if before_send is not None and takes_before_send(self.client.call):
                return self.client.call("execute_sql", request, timeout_s=timeout + TRANSPORT_MARGIN_S,
                                        before_send=before_send)
            if before_send is not None:
                before_send()
            return self.client.call("execute_sql", request, timeout_s=timeout + TRANSPORT_MARGIN_S)
        except SupersetCallTimedOut as exc:
            # Superset took the statement and was still running it at the time limit plus the margin: its own limit
            # takes effect only once the database call returns, so the statement outran it. The statement's cost,
            # as Superset's own `timed_out` answer is, never Superset being unavailable.
            raise QueryTimedOut("the statement was still running in Superset past its time limit") from exc
        except TERMINAL_REFUSALS as exc:
            self._remember(exc)
            raise

    def _hold(self) -> None:
        """Refuse a call of this adapter's client, as the person not shown bound (`ConnectionNotBound`, which the
        request ends as), while the adapter is on Oracle and not marked bound."""
        if self.dialect == "oracle" and self._bound_to is None:
            refusal = ConnectionNotBound("a call was asked before Superset's session for this person was shown to be "
                                         "the snapshot's, so it was not made")
            self._remember(refusal)
            raise refusal

    def _remember(self, exc: SupersetRefusal | ExtensionMissing) -> None:
        """Keep `exc` as the refusal the request ends as (`terminal_refusal`): the first, unless a refusal of the
        caller comes later."""
        kept = self._terminal_refusal
        if kept is None or (isinstance(exc, SupersetRefusedCaller) and not isinstance(kept, SupersetRefusedCaller)):
            self._terminal_refusal = exc

    def _as_superset_runs(self, sent: str, request: dict, timeout: int, *,
                          rules: dict[str, bool | None] | None = None, withheld: bool = False,
                          ahead: Callable[[], None] | None = None) -> dict:
        """Superset's dry run of `request` (the statement `sent`, with the options its real call carries; `timeout` its
        time limit), asked only once the extension's `tables_read` (which reads no text the database's own template
        processor would read as more than text, and never renders one) has answered for `sent` and its answer is
        checked: every table mnemiq reads in `sent` is one Superset's access check reads in it, of one catalog, and
        those `sent` names no catalog of are of one together (`executed.check_tables_read`), and Superset would run it
        as mnemiq reads it were a row rule to apply to every table it reads, each place a table is read under its rule
        (`tables_read`'s `ruled`, held by `executed.check_executed` with a rule on every table), so for whoever's
        rules apply. So nothing reaches `execute_sql`, which renders a statement as a template, before then. The dry
        run is then held to the rules `table_rules` says apply to the caller (`executed.check_executed`): `rules`,
        where the caller read them already, else the request's answers (`_table_rules`). `withheld` gives the dry
        run's error its class only (`_class_only`). Raises `RefusedStatement` when any check fails, what Superset's own
        refusal of the dry run raises from a run, and `SupersetUnavailable` where Superset does not answer the
        extension. `ahead` is read before each call, and raises what withholds the statement."""
        ahead = ahead or (lambda: None)
        ahead()
        read = self._tables_read(sent, ahead)
        check_tables_read(sent, None if read is None else read.tables, schema=self._schema, dialect=self.dialect)
        check_executed(sent, read.ruled, rules=dict.fromkeys(physical_reads(sent, dialect=self.dialect), True),
                       dialect=self.dialect)
        ahead()
        payload = self._class_only(self._call({**request, "dry_run": True}, timeout), withheld=withheld, sent=sent)
        check_execute_response(payload)
        executed = executed_sql(payload)
        check_executed(sent, executed, rules=self._table_rules(sent) if rules is None else rules,
                       dialect=self.dialect, limit=request.get("limit"))
        return payload

    def _tables_read(self, sent: str, ahead: Callable[[], None] = lambda: None) -> TablesRead | None:
        """The tables Superset's access check reads in `sent`, and its rendering with a rule on every one of them, as the
        extension's `tables_read` answers, or None where mnemiq cannot tell; for None the extension is asked whether it offers `tables_read` at all, and one that does
        not ends the request (`ExtensionMissing`), as a refusal of the caller does. Superset not answering is raised
        (`SupersetUnavailable`)."""
        try:
            read = tables_read(self.client, database_id=self._database_id, schema=self._schema, sql=sent)
            if read is None:
                ahead()
                require_tables_read(self.client, ahead=ahead)
        except (*TERMINAL_REFUSALS, ExtensionMissing) as exc:
            self._remember(exc)
            raise
        if read is not None:
            self._catalogs_read.update(catalog for catalog, _, _ in read.tables)
        return read

    def table_rules(self, names: Sequence[str]) -> dict[str, bool | None]:
        """Whether a row rule applies to the caller on each of `names`, tables in the adapter's schema by their names
        as Superset shows them, as the extension's `table_rules` answers (`extension.table_rules_apply`): from what a
        statement of this request was told about a table, and asked, `TABLE_RULES_BATCH` names a call, for the rest.
        None where mnemiq cannot tell, which this method asks again each time. One adapter serves one request, so
        nothing is answered from another. Superset not answering is raised (`SupersetUnavailable`), and so is a refusal
        of the caller, which the request ends as (`terminal_refusal`)."""
        missing = [name for name in dict.fromkeys(names) if self._rules.get((self._schema, name)) is None]
        if missing:
            try:
                told = table_rules_apply(self.client, database_id=self._database_id, schema=self._schema,
                                         tables=missing, raise_unavailable=True)
            except TERMINAL_REFUSALS as exc:
                self._remember(exc)
                raise
            self._rules.update({(self._schema, name): applies for name, applies in told.items()})
        return {name: self._rules.get((self._schema, name)) for name in names}

    def _table_rules(self, sent: str, *, require: bool = True,
                     ahead: Callable[[], None] | None = None) -> dict[str, bool | None]:
        """Whether a row rule applies to the caller on each table `sent` reads (`executed.physical_reads`), as the
        extension's `table_rules` answered in this request: asked only for the tables no statement of the request has
        been answered for, one call for each schema that holds them, a table the statement does not qualify in the
        adapter's schema, as Superset qualifies it, and each answer, None included, kept for the request's later
        statements. A table named by a catalog, or by no plain name, is not asked about, and reads as one mnemiq cannot
        tell of. Where any reads so and `require` (every statement but a read of PostgreSQL's catalogue), the
        extension is asked, once in the request, whether it offers `table_rules` at all; one that does not ends the
        request (`ExtensionMissing`). A refusal of the caller ends it too. Superset not answering is raised
        (`SupersetUnavailable`), never read as cannot tell, and kept for nothing. Raises `RefusedStatement` for a text
        that is not one statement. `ahead`, where given, is read before each call, and raises what withholds the
        statement."""
        read = physical_reads(sent, dialect=self.dialect)
        by_schema: dict[str, list[str]] = {}
        for catalog, schema, name in read.values():
            if not catalog and name and (schema or self._schema, name) not in self._rules:
                by_schema.setdefault(schema or self._schema, []).append(name)
        try:
            for schema, names in by_schema.items():
                told = table_rules_apply(self.client, database_id=self._database_id, schema=schema, tables=names,
                                         raise_unavailable=True, ahead=ahead)
                self._rules.update({(schema, name): applies for name, applies in told.items()})
            rules = {key: self._rules.get((schema or self._schema, name)) if not catalog and name else None
                     for key, (catalog, schema, name) in read.items()}
            if require and None in rules.values() and not self._rules_offered:
                if ahead is not None:
                    ahead()
                require_table_rules(self.client, ahead=ahead)
                self._rules_offered = True
        except (*TERMINAL_REFUSALS, ExtensionMissing) as exc:
            self._remember(exc)
            raise
        return rules


class _HeldClient:
    """The client of a held adapter: `client`, whose every call but the extension's `session_binding` waits on the
    binding (`SupersetSqlAdapter._hold`), so no statement and no other tool of the request reaches Superset on Oracle
    before the runtime marks `adapter` bound. The extension's presence probe (`extension.PRESENCE_PROBE`, its
    `dataset_metrics` of no dataset, which it answers without touching Superset) is let through with exactly its own
    request, so a Superset without the check's tool is told from one without the extension. It carries `client`'s
    credential and nothing else of its own."""

    def __init__(self, client: SupersetMcp, adapter: SupersetSqlAdapter) -> None:
        self._client = client
        self._adapter = adapter

    @property
    def credential(self):
        return self._client.credential

    def call(self, tool: str, request: dict, before_send: Callable[[], None] | None = None, **options) -> dict:
        if tool != _BINDING_TOOL and (tool, request) != _PRESENCE_PROBE:
            self._adapter._hold()
        # After the wait for the binding, the check goes on to the client held, which reads it as its tool call goes
        # out; one that cannot take it has it read here.
        if before_send is None:
            return self._client.call(tool, request, **options)
        if takes_before_send(self._client.call):
            return self._client.call(tool, request, before_send=before_send, **options)
        before_send()
        return self._client.call(tool, request, **options)


def _never_under_a_told_rule(sent: str, rules: dict[str, bool | None], *, dialect: str) -> None:
    """Raise `SupersetQueryFailed`, before `sent` (a catalogue read) is sent, where the extension says a row rule
    applies to the caller on a table it reads (`rules`): its rows would not be all the table's."""
    for key, (catalog, schema, name) in physical_reads(sent, dialect=dialect).items():
        if rules.get(key) is True:
            table = ".".join(part for part in (catalog, schema, name) if part)
            logger.warning("A Superset row rule applies to %s for this caller, so mnemiq does not read the source's "
                           "catalogue through it, and the source answers nothing", table)
            raise SupersetQueryFailed(f"a row rule applies to {table} for the caller in Superset, so the source's "
                                      "catalogue cannot be read whole")


def _taken_whole(sent: str, payload: dict, *, dialect: str) -> None:
    """Return when Superset's answer to `sent`, a catalogue read, shows it read every row it asked for and delivered
    each; raise `SupersetQueryFailed` otherwise. The answer says how Superset ran the one statement
    (`statements[].executed_sql`, as Superset 7.0.0rc2 always does), and that statement is `sent` with no table under a
    row rule (`executed.check_unruled`); an answer saying nothing of it, or of more than one statement, is not taken,
    whatever the extension said of the rules on the tables `sent` reads, since that says nothing of how Superset ran
    it. And the rows it delivered are every row it reports (`_delivered_whole`). An answer that is an error, or a page
    cut to size, is left to be read as one: a cut page is asked for again smaller (`PostgresCatalogue._read`), and
    held to this then."""
    if payload.get("success") is not True or payload.get("_response_truncated"):
        return
    try:
        ran = executed_sql(payload)
    except RefusedStatement:
        logger.warning("Superset's answer to a catalogue read of the source does not say how it ran the one statement "
                       "sent, so the source answers nothing")
        raise SupersetQueryFailed("Superset's answer does not say how it ran the statement that reads the source's "
                                  "catalogue, so the catalogue cannot be read whole") from None
    try:
        columns = check_unruled(sent, ran, dialect=dialect)
    except RefusedStatement as exc:
        logger.warning("Superset did not run a catalogue read of the source as mnemiq sent it (%s), so the source "
                       "answers nothing", exc)
        raise SupersetQueryFailed(f"{exc}; the source's catalogue cannot be read whole") from None
    _delivered_whole(payload, payload["statements"][0], columns)


def _delivered_whole(payload: dict, statement: dict, columns: list[str]) -> None:
    """Raise `SupersetQueryFailed` unless the rows `payload`, a successful answer to a catalogue read Superset ran as
    sent, delivers are every row it says the statement answered: its columns are `columns`, the ones the statement
    answers with, in their order, on an empty page too; each row carries those and no other; and the count of rows
    Superset reports for the result (`row_count`) and for the one statement it ran (`statement`'s) is each the number
    of rows delivered, as Superset 7.0.0rc2 counts them. A page short of its rows would be read as the catalogue's
    last."""
    given, rows = payload.get("columns"), payload.get("rows")
    names = [column.get("name") if isinstance(column, dict) else None for column in given] \
        if isinstance(given, list) else None
    if names != columns:
        reason = f"carries the columns {names} where the statement answers with {columns}"
    elif not isinstance(rows, list) or not all(
            isinstance(row, dict) and len(row) == len(columns) and set(row) == set(columns) for row in rows):
        reason = "carries a row without exactly the statement's columns"
    else:
        reason = next((f"reports {count!r} rows for {counted} and delivered {len(rows)}"
                       for counted, count in (("the result", payload.get("row_count")),
                                              ("the statement", statement.get("row_count")))
                       if type(count) is not int or count != len(rows)), None)  # `type`: a bool is an int too
        if reason is None:
            return
    logger.warning("Superset's answer to a catalogue read of the source %s, so the source answers nothing", reason)
    raise SupersetQueryFailed(f"Superset's answer to a read of the source's catalogue {reason}, so the catalogue "
                              "cannot be read whole")


def _refuse_template_markers(sql: str) -> None:
    """Raise `SupersetQueryFailed` for a statement holding a marker `execute_sql` renders as a template."""
    for delimiter in JINJA_DELIMITERS:
        if delimiter in sql:
            raise SupersetQueryFailed(f"the statement holds {delimiter}, which Superset reads as a template "
                                      f"marker, so it was not sent; write the statement without {delimiter}")


def _refused_size(refused: SupersetResponseTooLarge) -> tuple[int, int] | None:
    """The bytes a refused answer held and the bytes Superset allows, read off its refusal, or None when it does not
    say."""
    found = _REFUSED_SIZE.search(refused.detail or "")
    if found is None:
        return None
    sent_bytes, allowed = (int(group.replace(",", "")) for group in found.groups())
    return (sent_bytes, allowed) if sent_bytes > 0 and allowed > 0 else None


def _outer_limit(sql: str, dialect: str) -> int | None:
    """The rows `sql` asks for at most, as `dialect` reads its outer row limit, never past the deciders' cap
    (`MAX_ROWS`): the bound an answer asked again stays under. None when the statement, or its limit, cannot be read.

    PostgreSQL's limit is its LIMIT. Oracle's is its row-limiting clause, `FETCH FIRST|NEXT n ROW|ROWS ONLY`, after
    an `OFFSET m ROWS` or not, and the bound is `n` either way, the most rows it returns. Superset puts `execute_sql`'s
    `limit` in that clause's place, as it does a LIMIT's (`set_limit_value` in `superset/sql/parse.py`). A share
    (`PERCENT`) and a count that keeps its ties (`WITH TIES`) are no number of rows, so neither is read: 15 rows asked
    in place of a 20 PERCENT that is 10 rows would answer more than the statement asks. Nor is a clause that states no
    count (`FETCH FIRST ROW ONLY`, one row), below which no re-ask could go."""
    try:
        tree = parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return None
    if not isinstance(tree, exp.Query):
        return None
    written = tree.args.get("limit")
    if written is None:
        return MAX_ROWS
    if dialect == "oracle":
        value = _fetched_rows(written)
    else:
        value = written.expression if isinstance(written, exp.Limit) else None
    if not isinstance(value, exp.Literal) or value.is_string or not value.this.isdigit():
        return None
    return min(int(value.this), MAX_ROWS)


def _fetched_rows(written: exp.Expression) -> exp.Expression | None:
    """The count of an Oracle row-limiting clause (`exp.Fetch`, sqlglot's `count`), or None for anything else, and
    for a clause whose count is a share of the rows or keeps its ties."""
    if not isinstance(written, exp.Fetch):
        return None
    options = written.args.get("limit_options")
    if options is not None and (options.args.get("percent") or options.args.get("with_ties")):
        return None
    return written.args.get("count")


def _payload_size(payload: dict) -> int:
    """The bytes `payload` takes as JSON, near enough to Superset's own measure of a response, rows twice and all."""
    return len(json.dumps(payload, default=str).encode())


def _tuples(table: pa.Table) -> list[tuple]:
    """`table`'s rows as tuples, each in column order."""
    return [tuple(row.values()) for row in table.to_pylist()]


def _superset_timeout(timeout_s: float) -> int:
    """`timeout_s` as whole seconds in the range Superset accepts, rounded up so a statement never gets less time than
    it was given."""
    low, high = _SUPERSET_TIMEOUT_RANGE
    return max(low, min(high, math.ceil(timeout_s)))

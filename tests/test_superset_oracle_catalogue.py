"""Superset mode on Oracle reads live, once per request, the functions a schema defines, what each name a statement
calls reaches through a synonym, and the schema's virtual columns: through the extension's `catalogue_read`
(`mnemiq.superset.extension.catalogue_read`), whose answers `mnemiq.superset.oracle_catalogue.OracleCatalogue` shapes
as the guards read them, a statement's calls asked by name (`resolve_called_functions`). On PostgreSQL the catalogue is
read as it always was, from `pg_catalog` through `execute_sql`.

What the tool itself runs is `tests/test_superset_extension_catalogue_read.py`'s.
"""

from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

import pytest
from sqlglot import parse_one

from mnemiq.sql.authz_guard import check_unmodelled_calls
from mnemiq.sql.functions import FunctionInventory, called_names, inventory_from, opaque_columns
from mnemiq.sql.verdict import RefusalCode
from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.binding import ConnectionNotBound
from mnemiq.superset.client import (
    SupersetDenied,
    SupersetPermissionDenied,
    SupersetRefusedCaller,
    SupersetToolError,
    SupersetUnavailable,
)
from mnemiq.superset.extension import (
    MAX_CALLED_NAMES,
    TOOL_PREFIX,
    CatalogueRefused,
    CatalogueUnread,
    ExtensionMissing,
    ExtensionOutdated,
    catalogue_read,
)
from mnemiq.superset.oracle_catalogue import NotReadOnOracle, OracleCatalogue
from mnemiq.superset.payload import SupersetQueryFailed
from mnemiq.superset.pg_catalog import PostgresCatalogue
from tests.superset_extension_path import use_extension_source
from tests.superset_fake import RecordingClient

use_extension_source()

from agenticfabriq.mnemiq import reads  # noqa: E402

TOOL = TOOL_PREFIX + "catalogue_read"

# Superset mode's dialect is Oracle's in every test here, as boot sets it for a snapshot read from Oracle.
pytestmark = pytest.mark.usefixtures("superset_oracle")

# The catalogue every adapter test reads, as the extension answers it: the functions and virtual columns by kind, and
# each synonym's verdict by name.
FUNCTIONS = [["pkg_member"], ["tax"]]
VERDICTS = {"alias": "function", "far_alias": "link", "pub_udf": "function", "add_days": "link"}
VIRTUAL = [["ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'], ["ORDERS", "TOTAL", '"QTY"*"PRICE"']]


# What each qualified call the catalogue above is asked about reaches; one it does not hold is placed at no user's code.
PLACED = {("SHOP", "TAX"): "function"}


def _qualified_rows(calls, verdicts) -> list[list[str]]:
    """The qualified kind's rows for `calls`, each its parts padded to three and its verdict, as the tool answers."""
    return sorted([*call, *[""] * (3 - len(call)), verdicts.get(tuple(call), "placed")] for call in calls)


def answering(*, page: int | None = None, verdicts: dict = VERDICTS, placed: dict = PLACED):
    """The extension's `catalogue_read`, answering the catalogue above, `page` rows at a time where given, after the
    row asked, as the tool does; the synonyms of the names asked alone, and the qualified calls of the pairs asked."""
    def answer(request: dict) -> dict:
        assert set(request) <= {"database_id", "schema", "kind", "after", "names", "calls"}, request
        if request["kind"] == "synonyms":
            rows = sorted([name, verdicts[name]] for name in request["names"] if name in verdicts)
        elif request["kind"] == "qualified":
            rows = _qualified_rows(request["calls"], placed)
        else:
            rows = {"functions": FUNCTIONS, "stored_virtual_columns": VIRTUAL}[request["kind"]]
        rows = [row for row in rows if "after" not in request or tuple(row) > tuple(request["after"])]
        kept = rows if page is None else rows[:page]
        return {"rows": kept, "more": len(kept) < len(rows)}
    return answer


def oracle_adapter(answer=None, *, schema: str = "shop", held: bool = False) -> SupersetSqlAdapter:
    return SupersetSqlAdapter(RecordingClient(answering() if answer is None else answer), database_id=7,
                              schema=schema, held=held)


def asked(adapter: SupersetSqlAdapter) -> list[tuple[str, dict]]:
    return [(call.tool, call.request) for call in adapter.client.calls]


# --- mnemiq's reading of the tool's answer ---------------------------------------------------------------------------


class Reading:
    """mnemiq's Superset client, stood in: each call answered by `answer` (a function of the request, an answer or an
    exception), the answer passed through JSON as it arrives, every call recorded."""

    def __init__(self, answer) -> None:
        self.answer = answer
        self.calls: list[tuple[str, dict]] = []

    def call(self, tool, request, *, timeout_s=None):
        self.calls.append((tool, json.loads(json.dumps(request))))
        found = self.answer(request) if callable(self.answer) else self.answer
        if isinstance(found, Exception):
            raise found
        return json.loads(json.dumps(found))


def read_by(client, kind: str = "functions", after=None, names=None, calls=None):
    return catalogue_read(client, database_id=7, schema="SHOP", kind=kind, after=after, names=names, calls=calls)


def _superset_lookups(monkeypatch, database) -> None:
    from tests.test_superset_extension_catalogue_read import SecurityException

    def find_by_id(database_id, *args, **options):
        return database if database_id == 7 else None

    for name, attributes in {"superset": {"security_manager": SimpleNamespace(raise_for_access=lambda **o: None)},
                             "superset.daos": {}, "superset.daos.database": {
                                 "DatabaseDAO": SimpleNamespace(find_by_id=find_by_id)},
                             "superset.exceptions": {"SupersetSecurityException": SecurityException},
                             "superset.sql": {}, "superset.sql.parse": {"Table": lambda *a: SimpleNamespace(
                                 table=a[0])}}.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)


def test_mnemiqs_client_reads_what_the_tool_answers(monkeypatch):
    """The join of the two ends: the extension's own tool, over Superset's lookups and the database stood in, answering
    mnemiq's own requests, read by mnemiq's client, and the names a statement calls asked by name."""
    from tests.test_superset_extension_catalogue_read import Database

    _superset_lookups(monkeypatch, Database([]))
    client = Reading(reads.catalogue_read)
    assert read_by(client) == ([("pkg_member",), ("tax",)], False)
    assert read_by(client, "synonyms", names=["add_days", "alias", "upper"]) == (
        [("add_days", "link"), ("alias", "function")], False)
    assert client.calls == [(TOOL, {"database_id": 7, "schema": "SHOP", "kind": "functions"}),
                            (TOOL, {"database_id": 7, "schema": "SHOP", "kind": "synonyms",
                                    "names": ["add_days", "alias", "upper"]})]
    found = OracleCatalogue(lambda kind, after, names: read_by(client, kind, after, names))
    assert found.resolve_called_functions(["add_days", "alias", "tax", "upper", "linked", "pub_udf"]) == (
        ["alias", "pub_udf", "tax"], ["add_days", "linked"])


@pytest.mark.parametrize("answer", [
    {"rows": [["a"]]}, {"more": False}, {"rows": [["a"]], "more": False, "extra": 1}, {"rows": "a", "more": False},
    {"rows": [["a"]], "more": "false"}, {"rows": [["a"]], "more": 0}, {"rows": [["a", "b"]], "more": False},
    {"rows": [[1]], "more": False}, {"rows": [[None]], "more": False}, {"rows": ["a"], "more": False},
    {"rows": [["b"], ["a"]], "more": False}, {"rows": [["a"], ["a"]], "more": False}, {"rows": [], "more": True},
    {"refused": "request", "field": "kind"}, {"unread": False}, {"unread": True, "more": False}, [],
], ids=["no-more", "no-rows", "saying-more", "rows-not-a-list", "more-a-text", "more-a-number", "too-wide",
        "a-number", "a-null", "a-row-not-a-list", "out-of-order", "repeated", "more-with-nothing", "refused",
        "unread-false", "unread-saying-more", "not-an-object"])
def test_an_answer_of_no_kind_the_tool_gives_is_refused_as_unreadable(answer):
    """Read strictly: exactly `{"rows": [...], "more": <a boolean>}`, each row a list of texts as wide as the kind's,
    strictly in order, and some rows where more are left. Anything else is an answer this mnemiq cannot read, which no
    retry changes (`CatalogueRefused`): never an empty catalogue."""
    with pytest.raises(CatalogueRefused, match="cannot read"):
        read_by(Reading(answer))


@pytest.mark.parametrize(("answer", "raised", "said"), [
    ({"refused": "backend"}, CatalogueRefused, "not an Oracle database"),
    ({"too_large": True}, CatalogueRefused, "larger than"),
    ({"refused": "schema"}, ConnectionNotBound, None),
    ({"not_found": "database"}, SupersetDenied, "did not show"),
], ids=["not-oracle", "too-large", "another-schema", "not-shown"])
def test_an_answer_no_retry_changes_is_a_refusal(answer, raised, said):
    """A database that is not Oracle, a row too large for one answer, a session that does not log in as the schema
    and a database Superset does not show the person stay so for every later call: each is a refusal (a `SupersetRefusal`,
    which the decider reads as a source it cannot ask, never a statement to rewrite), the session's as the person not
    bound."""
    with pytest.raises(raised, match=said) as caught:
        read_by(Reading(answer))
    assert not isinstance(caught.value, CatalogueUnread)


def test_a_page_after_a_row_holds_only_rows_after_it():
    with pytest.raises(CatalogueRefused):
        read_by(Reading({"rows": [["a"], ["c"]], "more": False}), after=("b",))
    with pytest.raises(CatalogueRefused):
        read_by(Reading({"rows": [["b"]], "more": False}), after=("b",))
    assert read_by(Reading({"rows": [["c"]], "more": False}), after=("b",)) == ([("c",)], False)


def test_a_synonym_reaches_a_function_or_a_link_and_nothing_else():
    assert read_by(Reading({"rows": [["a", "function"], ["b", "link"]], "more": False}), "synonyms",
                   names=["a", "b"]) == ([("a", "function"), ("b", "link")], False)
    for reaches in ("table", "FUNCTION", ""):
        with pytest.raises(CatalogueRefused):
            read_by(Reading({"rows": [["a", reaches]], "more": False}), "synonyms", names=["a"])
    with pytest.raises(CatalogueRefused):
        read_by(Reading({"rows": [["c", "function"]], "more": False}), "synonyms", names=["a"])


def test_a_catalogue_the_tool_could_not_read_is_superset_not_answering():
    with pytest.raises(CatalogueUnread) as caught:
        read_by(Reading({"unread": True}))
    assert isinstance(caught.value, SupersetUnavailable)


MASKED = ("Error: Internal error in extensions.agenticfabriq.mnemiq.catalogue_read: An unexpected error occurred. "
          "Error ID: 3f9c0a1b. Please contact support if this persists.")


def masked(tool: str = "catalogue_read") -> SupersetToolError:
    return SupersetToolError(f"Superset's {tool} tool failed", detail=MASKED.replace("catalogue_read", tool))


def test_an_extension_without_the_tool_is_an_older_extension():
    """Settled as `session_binding` settles it: the tool asked again with an empty request, then the extension's own
    probe, so an extension older than the tool is `ExtensionOutdated`, needed by Superset mode on Oracle."""
    client = Reading(lambda request: {"datasets": []} if request == {"dataset_ids": []} else masked())
    with pytest.raises(ExtensionOutdated) as outdated:
        read_by(client)
    assert outdated.value.needed_by == "Superset mode on Oracle"
    assert [request for _, request in client.calls] == [{"database_id": 7, "schema": "SHOP", "kind": "functions"},
                                                        {}, {"dataset_ids": []}]


def test_a_superset_without_the_extension_is_named():
    client = Reading(lambda request: masked("dataset_metrics" if request == {"dataset_ids": []} else "catalogue_read"))
    with pytest.raises(ExtensionMissing) as missing:
        read_by(client)
    assert not isinstance(missing.value, ExtensionOutdated)


def test_the_tools_own_failure_is_unread():
    client = Reading(lambda request: {"refused": "request", "field": "database_id"} if request == {} else masked())
    with pytest.raises(CatalogueUnread):
        read_by(client)
    with pytest.raises(CatalogueUnread):
        read_by(Reading(SupersetToolError("Superset's catalogue_read tool failed", detail="Error: boom")))


def test_superset_not_answering_and_a_refusal_of_the_caller_are_raised():
    with pytest.raises(SupersetUnavailable) as caught:
        read_by(Reading(SupersetUnavailable("Superset did not answer")))
    assert not isinstance(caught.value, CatalogueUnread)
    with pytest.raises(SupersetPermissionDenied):
        read_by(Reading(SupersetPermissionDenied("no")))


# --- OracleCatalogue ---------------------------------------------------------------------------------------------------


def catalogue(answer=None, *, page: int | None = None) -> tuple[OracleCatalogue, list]:
    sent: list = []
    answer = answering(page=page) if answer is None else answer

    def read(kind, after, names):
        sent.append((kind, after, names))
        request = {"kind": kind, **({"after": list(after)} if after is not None else {}),
                   **({"calls" if kind == "qualified" else "names": list(names)} if names is not None else {})}
        found = answer(request)
        return [tuple(row) for row in found["rows"]], found["more"]
    return OracleCatalogue(read), sent


def test_the_names_a_statement_calls_are_answered_as_direct_modes_per_name_answer():
    """(defined, unresolvable) among the names asked, as direct mode's `resolve_called_functions`: the schema's own
    functions and packages' members, and the synonyms that reach a function, defined; the synonyms Oracle would follow
    over a database link, or whose chain cannot be followed, unresolvable; a name defined wins an overlap. Only the
    names asked reach the synonyms read, each once, folded to lower case and sorted."""
    found, sent = catalogue()
    assert found.resolve_called_functions(["TAX", "alias", "far_alias", "upper", "add_days"]) == (
        ["alias", "tax"], ["add_days", "far_alias"])
    assert [entry for entry in sent if entry[0] == "synonyms"] == [
        ("synonyms", None, ["add_days", "alias", "far_alias", "tax", "upper"])]
    assert found.resolve_called_functions([]) == ([], [])


def test_each_name_is_asked_once_per_catalogue():
    found, sent = catalogue()
    found.resolve_called_functions(["alias", "upper"])
    found.resolve_called_functions(["alias", "upper", "pub_udf"])
    assert [names for kind, _, names in sent if kind == "synonyms"] == [["alias", "upper"], ["pub_udf"]]
    assert [kind for kind, _, _ in sent].count("functions") == 1


def test_more_names_than_one_call_takes_are_asked_in_batches():
    found, sent = catalogue()
    names = [f"n{i:03d}" for i in range(MAX_CALLED_NAMES * 2 + 1)]
    found.resolve_called_functions(names)
    batches = [asked_names for kind, _, asked_names in sent if kind == "synonyms"]
    assert [len(batch) for batch in batches] == [MAX_CALLED_NAMES, MAX_CALLED_NAMES, 1]
    assert [name for batch in batches for name in batch] == names


def test_the_whole_inventory_is_not_read_on_oracle():
    """A whole-source answer would need every synonym the session sees, which is never read: asked for one (a statement
    whose calls cannot be read), the catalogue refuses, so the statement is refused rather than decided on part of
    it. Oracle's builtins are not read either: its binder takes a builtin before a user function of the same name."""
    found, sent = catalogue()
    for method in ("user_functions", "unresolvable_aliases", "reachable_user_functions", "builtin_functions"):
        with pytest.raises(NotReadOnOracle):
            getattr(found, method)()
    assert sent == []


def test_the_virtual_columns_are_read_page_after_page_from_the_last_row_read():
    found, sent = catalogue(page=1)
    assert found.virtual_columns() == [("ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'), ("ORDERS", "TOTAL",
                                                                                    '"QTY"*"PRICE"')]
    assert sent == [("stored_virtual_columns", None, None),
                    ("stored_virtual_columns", ("ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'), None)]
    found, sent = catalogue(page=1)
    assert found.resolve_called_functions(["alias"]) == (["alias"], [])
    assert [entry for entry in sent if entry[0] == "functions"] == [("functions", None, None),
                                                                     ("functions", ("pkg_member",), None)]


@pytest.mark.parametrize("method", ["resolve", "virtual_columns"])
@pytest.mark.parametrize("on_page", [1, 2])
def test_a_read_that_fails_raises_never_an_empty_catalogue(method, on_page):
    """On the first page or a later one: the failure is raised, and nothing read before it is answered."""
    pages: list = []

    def answer(request):
        pages.append(request)
        if len(pages) >= on_page:
            raise CatalogueUnread("the extension could not read the catalogue")
        return answering(page=1)(request)

    found, _ = catalogue(answer)
    with pytest.raises(CatalogueUnread):
        found.resolve_called_functions(["alias"]) if method == "resolve" else found.virtual_columns()


def test_a_failed_read_is_not_remembered():
    failing = [True]

    def answer(request):
        if failing[0] and request["kind"] == "synonyms":
            raise CatalogueUnread("the extension could not read the catalogue")
        return answering()(request)

    found, sent = catalogue(answer)
    with pytest.raises(CatalogueUnread):
        found.resolve_called_functions(["alias"])
    failing[0] = False
    assert found.resolve_called_functions(["alias"]) == (["alias"], [])
    assert [names for kind, _, names in sent if kind == "synonyms"] == [["alias"], ["alias"]]


# --- the adapter on Oracle ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("schema", "stored"), [("shop", "SHOP"), ("OrderItems", "OrderItems"), ("SHOP", "SHOP")])
def test_the_adapter_reads_through_the_tool_with_the_schema_as_oracle_stores_it(schema, stored):
    """Every kind through `catalogue_read`, on the adapter's database, the schema as Oracle stores it
    (`names.stored_name` of the setting, as the snapshot's job records it), and nothing through `execute_sql`."""
    adapter = oracle_adapter(schema=schema)
    assert adapter.resolve_called_functions(["alias", "add_days", "upper"]) == (["alias"], ["add_days"])
    assert adapter.virtual_columns() == [("ORDERS", "LEAKED", '"SHOP"."TAX"("ID")'),
                                         ("ORDERS", "TOTAL", '"QTY"*"PRICE"')]
    base = {"database_id": 7, "schema": stored}
    assert asked(adapter) == [(TOOL, {**base, "kind": "functions"}),
                              (TOOL, {**base, "kind": "synonyms", "names": ["add_days", "alias", "upper"]}),
                              (TOOL, {**base, "kind": "stored_virtual_columns"})]


def test_the_schema_is_mapped_by_the_adapters_own_dialect(superset_dialect_as):
    """An adapter named Oracle's maps its schema as Oracle stores it, whatever dialect the process was put in."""
    superset_dialect_as("postgres")
    adapter = SupersetSqlAdapter(RecordingClient(answering()), database_id=7, schema="shop", dialect="oracle")
    adapter.virtual_columns()
    assert {call.request["schema"] for call in adapter.client.calls} == {"SHOP"}


def test_each_kind_is_read_once_per_adapter_and_handed_out_as_a_copy():
    adapter = oracle_adapter()
    for _ in range(3):
        columns = adapter.virtual_columns()
        columns.append(("x", "y", "z"))
        adapter.resolve_called_functions(["alias"])
    assert ("x", "y", "z") not in adapter.virtual_columns()
    assert len(adapter.client.calls) == 3


@pytest.mark.parametrize("method", ["introspect", "list_columns", "foreign_keys", "view_definitions"])
def test_no_table_catalogue_is_read_on_oracle(method):
    """A snapshot served on Oracle was enriched directly from Oracle, so the adapter reads no tables, columns, keys or
    views of its own: each asked raises a refusal saying so, never an attribute error, and nothing is sent."""
    adapter = oracle_adapter()
    with pytest.raises(NotReadOnOracle, match="enriched directly from Oracle"):
        getattr(adapter, method)()
    assert adapter.client.calls == []


def test_oracles_binder_prefers_its_builtins_and_postgresqls_is_not_said_to():
    """Oracle takes a builtin before a schema function of the same name, as direct mode measured
    (`OracleAdapter.binder_prefers_builtins`); on PostgreSQL the adapter says nothing of it, as before, and reads its
    catalogue as before."""
    assert oracle_adapter().binder_prefers_builtins is True
    postgres = SupersetSqlAdapter(RecordingClient({}), database_id=7, schema="public", dialect="postgres")
    assert postgres.binder_prefers_builtins is False
    assert postgres.unresolvable_aliases() == []
    assert postgres.client.calls == []
    assert isinstance(postgres._catalogue, PostgresCatalogue)
    assert isinstance(oracle_adapter()._catalogue, OracleCatalogue)
    with pytest.raises(SupersetQueryFailed, match="Oracle"):
        postgres.resolve_called_functions(["tax"])


def test_a_held_adapter_reads_no_catalogue_before_it_is_bound():
    client = RecordingClient(answering())
    adapter = SupersetSqlAdapter(client, database_id=7, schema="shop", held=True)
    with pytest.raises(ConnectionNotBound):
        adapter.resolve_called_functions(["alias"])
    assert client.calls == []
    adapter.mark_bound((7, "freepdb1", "SHOP"))
    assert adapter.resolve_called_functions(["alias"]) == (["alias"], [])


@pytest.mark.parametrize("refusal", [
    lambda: ExtensionOutdated(TOOL, needed_by="Superset mode on Oracle"), lambda: ExtensionMissing(TOOL),
    lambda: SupersetRefusedCaller("Superset did not accept this sign-in"),
    lambda: SupersetPermissionDenied("the caller's roles lack the tool"),
], ids=["outdated", "missing", "refused-caller", "permission-denied"])
def test_a_refusal_no_retry_can_pass_ends_the_request(refusal):
    """An extension without the tool, or none, and a refusal of the caller stay the same for every later call of the
    request, so the adapter keeps it as the refusal the request ends as (`terminal_refusal`)."""
    raised = refusal()
    adapter = oracle_adapter(raised)
    with pytest.raises(type(raised)):
        adapter.virtual_columns()
    assert adapter.terminal_refusal is raised


@pytest.mark.parametrize(("answer", "kept"), [
    ({"refused": "backend"}, CatalogueRefused), ({"too_large": True}, CatalogueRefused),
    ({"rows": "a", "more": False}, CatalogueRefused), ({"refused": "schema"}, ConnectionNotBound),
    ({"not_found": "database"}, SupersetDenied),
], ids=["not-oracle", "too-large", "unreadable", "another-schema", "not-shown"])
def test_an_answer_no_retry_changes_ends_the_request_and_no_statement_is_rewritten_for_it(answer, kept):
    """Kept as the refusal the request ends as, and read by the decider as a source it could not ask (not retried),
    never as one whose inventory a rewrite of the statement could clear."""
    adapter = oracle_adapter(answer)
    inventory = inventory_from(adapter, called=frozenset({"upper"}))
    assert isinstance(adapter.terminal_refusal, kept)
    assert not inventory.available and inventory.unanswered
    assert check_unmodelled_calls(parse_one("SELECT upper(region) FROM orders", read="oracle"), inventory, "oracle",
                                  "oracle").code.value == "source_unavailable"


def test_a_catalogue_the_tool_could_not_read_is_not_kept_as_the_requests_refusal():
    adapter = oracle_adapter({"unread": True})
    with pytest.raises(CatalogueUnread):
        adapter.virtual_columns()
    assert adapter.terminal_refusal is None


# --- what the guards read ----------------------------------------------------------------------------------------------


def _decided(adapter, sql: str):
    """What the decider asks and refuses for `sql` on `adapter`: the inventory for the names the statement calls, as
    `decide` asks it, and `check_unmodelled_calls`'s verdict."""
    ast = parse_one(sql, read="oracle")
    inventory = inventory_from(adapter, called=called_names(ast, "oracle", "oracle"))
    return inventory, check_unmodelled_calls(ast, inventory, "oracle", "oracle")


def test_the_inventory_is_asked_for_the_names_a_statement_calls():
    """Per name, as direct mode asks Oracle (`binder_prefers_builtins` and `resolve_called_functions`): the names the
    statement calls and those its virtual columns call, and no others."""
    adapter = oracle_adapter()
    inventory, refused = _decided(adapter, "SELECT upper(region) FROM orders")
    assert refused is None
    assert inventory.asked_names == frozenset({"upper", "tax", '"SHOP"."TAX"'})
    assert inventory.binder_prefers_builtins and inventory.available
    [names] = [call.request["names"] for call in adapter.client.calls if call.request["kind"] == "synonyms"]
    assert names == ["tax", "upper"]


@pytest.mark.parametrize(("sql", "subject"), [
    ("SELECT tax(id) FROM orders", "tax"), ("SELECT shop_pkg.pkg_member(id) FROM orders", "pkg_member"),
    ("SELECT alias(id) FROM orders", "alias"), ("SELECT far_alias(id) FROM orders", "far_alias"),
    ("SELECT add_days(id, 1) FROM orders", "add_days"),
], ids=["own-function", "package-member", "synonym-of-a-function", "synonym-over-a-link", "unresolvable-chain"])
def test_a_call_of_a_schema_function_or_an_unresolvable_synonym_is_refused(sql, subject):
    """`add_days` is a name sqlglot knows, and the synonym of it the schema holds cannot be followed to its end: it is
    refused for that, as a synonym over a database link is."""
    _, refused = _decided(oracle_adapter(), sql)
    assert refused is not None and refused.subject == subject


def test_a_call_of_oracles_own_code_the_allow_list_leaves_out_is_refused_in_its_own_sentence():
    """The tool answers `oracle` for a member of Oracle's own package the allow-list leaves out: refused, as a call the
    source's own function is, in a sentence of its own."""
    adapter = oracle_adapter(answering(placed={**PLACED, ("UTL_MATCH", "EDIT_DISTANCE"): "oracle"}))
    inventory, refused = _decided(adapter, "SELECT utl_match.edit_distance(region, region) FROM orders")
    assert refused is not None and refused.code is RefusalCode.UNMODELLED_CALL, refused
    assert "Oracle's own code" in refused.message and "defined by this source itself" not in refused.message, refused
    _, own = _decided(oracle_adapter(), "SELECT shop.tax(id) FROM orders")
    assert own is not None and "defined by this source itself" in own.message, own


def test_a_table_read_through_an_unresolvable_synonym_is_not_refused_for_it():
    """An unresolvable name refuses only a call spelling it: a statement that reads `add_days` as a table, or calls no
    function, is not refused by it."""
    adapter = oracle_adapter()
    for sql in ("SELECT * FROM add_days", "SELECT region FROM orders"):
        _, refused = _decided(adapter, sql)
        assert refused is None, sql


def test_a_statement_whose_calls_cannot_be_read_is_refused_and_a_rewrite_may_pass():
    """With no names to ask, the whole inventory would be needed, which is not read on Oracle: the statement is refused
    as one this engine cannot confirm, a refusal a rewrite of the statement can clear."""
    inventory = inventory_from(oracle_adapter())
    assert not inventory.available and not inventory.unanswered and inventory.reason == "NotReadOnOracle"
    refused = check_unmodelled_calls(parse_one("SELECT region FROM orders", read="oracle"), inventory, "oracle",
                                     "oracle")
    assert refused is not None and refused.repairable_override is True


def test_a_catalogue_that_cannot_be_read_refuses_every_statement_never_answers_as_none():
    """The tool could not read the catalogue: Superset not answering, so the inventory is unavailable and the source did
    not answer, and the virtual columns are unanswered: every statement is refused, never decided against an empty
    catalogue."""
    from mnemiq.sql.functions import Unanswered

    adapter = oracle_adapter({"unread": True})
    inventory = inventory_from(adapter, called=frozenset({"upper"}))
    assert not inventory.available and inventory.unanswered and inventory.reason == "CatalogueUnread"
    assert isinstance(opaque_columns(adapter, FunctionInventory.of(())), Unanswered)


def test_the_virtual_columns_whose_expressions_call_the_schemas_functions_are_opaque():
    adapter = oracle_adapter()
    inventory, _ = _decided(adapter, "SELECT total FROM orders")
    assert opaque_columns(adapter, inventory) == frozenset({("ORDERS", "LEAKED")})


def test_a_request_ended_by_an_answer_no_retry_changes_says_what_to_set():
    """The routes answer `CatalogueRefused` as Superset not being set up as mnemiq needs (503, mnemiq's sentence), and
    the session not logged in as the schema as the person not bound (403), as the binding check answers it."""
    from mnemiq.server.superset_refusals import superset_refusal

    for answer in ({"refused": "backend"}, {"too_large": True}, {"rows": "a", "more": False}):
        with pytest.raises(CatalogueRefused) as caught:
            read_by(Reading(answer))
        refused = superset_refusal(caught.value)
        assert refused.status == 503 and refused.detail == str(caught.value) and "{" not in refused.detail
    with pytest.raises(ConnectionNotBound) as caught:
        read_by(Reading({"refused": "schema"}))
    assert superset_refusal(caught.value).status == 403


# --- a call carrying a qualifier ---------------------------------------------------------------------------------------


QUALIFIED_VERDICTS = {("OTHER", "UPPER"): "function", ("SYN", "UPPER"): "function", ("FAR", "UPPER"): "link",
                      ("DBMS_LOB", "SUBSTR"): "placed", ("SHOP", "TAX"): "function"}


def qualifying(verdicts: dict = QUALIFIED_VERDICTS):
    """`answering`, with the qualified kind answered from `verdicts` (a pair it does not hold is `placed`)."""
    plain = answering()

    def answer(request: dict) -> dict:
        if request["kind"] != "qualified":
            return plain(request)
        return {"rows": _qualified_rows(request["calls"], verdicts), "more": False}
    return answer


def test_a_qualified_call_is_asked_with_its_qualifier_as_oracle_stores_it():
    found, sent = catalogue(qualifying())
    assert found.resolve_called_functions(["other.upper", '"Mixed"."Name"', "dbms_lob.substr", "far.upper",
                                           "upper"]) == (["other.upper"], ["far.upper"])
    [calls] = [names for kind, _, names in sent if kind == "qualified"]
    assert calls == [["DBMS_LOB", "SUBSTR"], ["FAR", "UPPER"], ["Mixed", "Name"], ["OTHER", "UPPER"]]
    assert [names for kind, _, names in sent if kind == "synonyms"] == [["upper"]]


def test_a_pair_the_tool_leaves_unanswered_ends_the_request():
    def answer(request):
        if request["kind"] == "qualified":
            return {"rows": [], "more": False}
        return answering()(request)

    found, _ = catalogue(answer)
    with pytest.raises(CatalogueRefused, match="cannot read"):
        found.resolve_called_functions(["other.upper"])


def test_a_name_longer_than_oracle_stores_is_not_asked_and_reaches_nothing():
    """An Oracle name is at most 128 characters: a longer one a statement's text holds (inside a literal, say) names no
    synonym, so it is never sent; a qualified one names nothing Oracle could run either, and is refused as a call this
    engine cannot follow."""
    found, sent = catalogue(qualifying())
    long = "x" * 129
    assert found.resolve_called_functions([long, "upper", f"other.{long}"]) == ([], [f"other.{long}"])
    assert [names for kind, _, names in sent if kind == "synonyms"] == [["upper"]]
    assert not [names for kind, _, names in sent if kind == "qualified"]


def test_the_adapter_resolves_qualified_calls_on_oracle_alone():
    assert oracle_adapter().resolves_qualified_calls is True
    assert SupersetSqlAdapter(RecordingClient({}), database_id=7, schema="public",
                              dialect="postgres").resolves_qualified_calls is False


@pytest.mark.parametrize(("sql", "subject"), [("SELECT OTHER.UPPER(REGION) AS R FROM ORDERS", "other.upper"),
                                              ("SELECT SYN.UPPER(REGION) AS R FROM ORDERS", "syn.upper"),
                                              ("SELECT FAR.UPPER(REGION) AS R FROM ORDERS", "far.upper")])
def test_a_call_qualified_by_another_schema_a_synonym_or_a_link_is_refused_in_superset_mode(sql, subject):
    adapter = SupersetSqlAdapter(RecordingClient(qualifying()), database_id=7, schema="shop")
    _, refused = _decided(adapter, sql)
    assert refused is not None and refused.subject == subject


def test_a_qualified_call_the_catalogue_places_at_oracles_own_code_is_decided():
    adapter = SupersetSqlAdapter(RecordingClient(qualifying()), database_id=7, schema="shop")
    _, refused = _decided(adapter, "SELECT DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S FROM ORDERS")
    assert refused is None


def test_a_call_the_rendering_composes_is_refused_where_the_schema_defines_it_in_superset_mode():
    """`LOWER_HEX(NOTE)` is sent as `LOWER(HEX(NOTE))`: the schema's own `HEX` is the call Oracle runs."""
    plain = answering()

    def answer(request: dict) -> dict:
        if request["kind"] == "functions":
            return {"rows": [["hex"], *FUNCTIONS], "more": False}
        return plain(request)

    _, refused = _decided(oracle_adapter(answer), "SELECT LOWER_HEX(NOTE) AS H FROM ORDERS")
    assert refused is not None and refused.subject == "hex"


def test_a_qualified_call_is_sent_to_the_tool_by_every_part_the_rendering_sends():
    adapter = SupersetSqlAdapter(RecordingClient(qualifying()), database_id=7, schema="shop")
    _decided(adapter, 'SELECT SYS.DBMS_LOB.SUBSTR(NOTE, 10, 1) AS S, "Other"."Upper"(NOTE) AS U, '
                      "DBMS_RANDOM.VALUE AS V FROM ORDERS")
    [calls] = [call.request["calls"] for call in adapter.client.calls if call.request["kind"] == "qualified"]
    # `SHOP.TAX` is the virtual column's call (`VIRTUAL`), asked with the statement's own.
    assert calls == [["DBMS_RANDOM", "VALUE"], ["Other", "Upper"], ["SHOP", "TAX"], ["SYS", "DBMS_LOB", "SUBSTR"]]


def test_a_qualified_row_names_a_call_asked_and_what_it_reaches():
    asked = [["OTHER", "UPPER"], ["SYS", "DBMS_LOB", "SUBSTR"]]
    rows = [["OTHER", "UPPER", "", "function"], ["SYS", "DBMS_LOB", "SUBSTR", "placed"]]
    assert read_by(Reading({"rows": rows, "more": False}), "qualified", calls=asked) == (
        [("OTHER", "UPPER", "", "function"), ("SYS", "DBMS_LOB", "SUBSTR", "placed")], False)
    for bad in ([["OTHER", "UPPER", "", "function"], ["X", "Y", "", "placed"]], [["other", "upper", "", "function"]],
                [["OTHER", "UPPER", "", "table"]], [["OTHER", "UPPER", "", "FUNCTION"]],
                [["OTHER", "", "UPPER", "function"]]):
        with pytest.raises(CatalogueRefused):
            read_by(Reading({"rows": bad, "more": False}), "qualified", calls=asked)


def test_a_name_no_oracle_name_can_be_is_never_sent():
    """A name that is blank once its spaces are taken off names no synonym and is not sent; a qualified call with such a
    part, or of four parts or more, is unresolvable, unasked."""
    found, sent = catalogue(qualifying())
    assert found.resolve_called_functions(["  ", '" ".upper', "a.b.c.d", "upper"]) == ([], ['" ".upper', "a.b.c.d"])
    assert [names for kind, _, names in sent if kind == "synonyms"] == [["upper"]]
    assert not [names for kind, _, names in sent if kind == "qualified"]


def test_a_call_of_three_parts_is_asked_with_its_three_parts():
    found, sent = catalogue(qualifying({("SYS", "DBMS_PIPE", "SEND_MESSAGE"): "function"}))
    assert found.resolve_called_functions(["sys.dbms_lob.substr", "sys.dbms_pipe.send_message"]) == (
        ["sys.dbms_pipe.send_message"], [])
    [calls] = [names for kind, _, names in sent if kind == "qualified"]
    assert calls == [["SYS", "DBMS_LOB", "SUBSTR"], ["SYS", "DBMS_PIPE", "SEND_MESSAGE"]]

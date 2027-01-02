"""What a request is shown of what enrichment read from a table's rows, where its grants keep some of those rows, or
the table's values, from it.

Enrichment reads a table's rows past the grants a request is later answered under: its columns' code lists and the
meanings grounded for them, the code scheme its values bound a column to, the column descriptions the model wrote
from those code lists, which may quote a value, the table facts it wrote from those descriptions, the examples written
from them and kept because they returned rows, and each column's row, distinct and null counts and its estimates.
`withhold` takes all of that out of a snapshot for each table a request may not be shown it of. Which tables those are
is each mode's own rule:

- in Superset mode, by what Superset says, asked as the person, of its row rules (`superset.harvested.values_scoped`,
  by `values_shown`);
- in direct mode, every table a row filter of the request's grants names; every view whose lineage reaches one,
  through the views it reads too, or cannot be read, as the deciders' view guard reads it (`sql.views.views_read_around`),
  since enrichment read the view's rows past the filter as well; every object, where no view's lineage can be read, the
  snapshot's view discovery having failed or none being recorded; and every table whose lookup-grounded code list joins
  one of those, since that list carries its labels, read from its rows (`filtered_scoped`, by `withheld_from`). A
  lookup-grounded code list whose join is recorded nowhere cannot say whose labels it carries, so its table is withheld
  from a request whose grants filter any table's rows; the runtime names such tables once per snapshot it loads
  (`unjoined_lookups`). A snapshot merged from several sources records each source's lookups as that source's own
  snapshot joins them (`FederatedSnapshot.lookups`). A request whose grants filter no row reads the snapshot itself.
  The examples a direct-mode request retrieves from the store's index, not from the snapshot, are drawn only from the
  tables it is not withheld from (`semantic.retrieval.retrieve`, given `withheld_from`), and the metric step is offered
  no value from the value index of a dimension on one (`metrics.offer.build_offer`, by the packet's `withheld`).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable

from mnemiq.authz.grants import GrantSet, rows_filtered
from mnemiq.contract import Snapshot
from mnemiq.contract.semantic import Example

__all__ = ["filtered_scoped", "lookup_sources", "reads", "unjoined_lookups", "withheld_from", "withhold"]

# Where a meaning was grounded from a lookup table's label column (`enrichment.grounding.ground_from_lookup`).
_LOOKUP = "lookup"

# Where a code's meaning was certified, in Verity, by a person: its provenance is known.
_CERTIFIED = "certified"

# What a withheld table's columns lose in the snapshot a request shows, beside their harvested values: the counts and
# estimates profiling read from its rows, past the grants as the values were.
_PROFILE = {"row_count": None, "distinct_count": None, "null_count": None, "estimate": None}


def reads(example: Example) -> set[str]:
    """The tables an example reads, as `compose_starters` reads them: its own, and those it names."""
    return {*example.tables, *([example.object_id] if example.object_id else [])}


def lookup_sources(snapshot: Snapshot) -> dict[str, set[str | None]]:
    """For each table holding a code list grounded from a lookup table, the tables those columns join, as the snapshot's
    relationships record them (`ground_from_lookup` reads a column's labels across each join of it); None where a
    column has no join recorded, which cannot say which table its labels came from."""
    joins: dict[tuple[str, str], set[str]] = {}
    for relationship in snapshot.relationships:
        for key in relationship.join_keys:
            joins.setdefault((relationship.from_, key.left), set()).add(relationship.to)
    sources: dict[str, set[str | None]] = {}
    for column in snapshot.columns:
        if any(value.source == _LOOKUP for value in column.coded_values):
            joined = joins.get((column.object_id, column.name), set())
            sources.setdefault(column.object_id, set()).update(joined or {None})
    return sources


def withhold(snapshot: Snapshot, keeps: Callable[[str], bool], *, harvested: bool, shown: bool) -> Snapshot:
    """`snapshot` with what enrichment read from the rows of every object `keeps` does not keep taken out: its columns'
    code lists, code schemes and descriptions, its table facts, and every example reading it; an example naming no
    table is taken out with them, as one that cannot say it reads none of them. With `shown`, the snapshot a request
    shows a person or the model (its cards, its schema, its starters and its prompt): such an object's columns lose
    their row, distinct and null counts and their estimates too. Without, the snapshot a request decides with keeps
    them, for the checks that never show them (the fan-out guard's uniqueness of a key).

    Where values were not `harvested`, the snapshot a request decides with is `snapshot` itself, and the one it shows
    still leaves out, beside such an object's counts, what the model wrote from a card carrying them: its columns'
    descriptions, its code schemes, its table facts and the examples reading it, and every code but those a person
    certified (`source` "certified"). A column keeps its description there only where a certified record stated it
    (`certified_fields` names it), as no model wrote it; a column with no such mark keeps none.

    Everything else is the snapshot's own. `snapshot` itself where nothing is taken out; it is never changed."""
    if not (harvested or shown):
        return snapshot
    columns = [column if keeps(column.object_id)
               else _withheld(column, harvested=harvested, shown=shown,
                              certified="description" in (column.certified_fields or ()))
               for column in snapshot.columns]
    facts = [facts for facts in snapshot.table_facts if keeps(facts.object_id)]
    examples = [example for example in snapshot.examples
                if (read := reads(example)) and all(keeps(table) for table in read)]
    corrections = [one for one in snapshot.corrections if (read := reads(one)) and all(keeps(table) for table in read)]
    if (all(new is old for new, old in zip(columns, snapshot.columns)) and len(facts) == len(snapshot.table_facts)
            and len(examples) == len(snapshot.examples) and len(corrections) == len(snapshot.corrections)):
        return snapshot
    update = {"columns": columns, "table_facts": facts, "examples": examples, "corrections": corrections}
    if (any(one.source == _CERTIFIED for one in snapshot.examples)
            and not any(one.source == _CERTIFIED for one in examples)):
        # Every certified example went, so the references to them go too: references with no example marked would say
        # that these were laid before any was marked, and that none left can be told from one of them
        # (`feedback.lay.unmarked_certified`).
        update["certified_refs"] = [ref for ref in snapshot.certified_refs if ref.object_type != "example"]
    return snapshot.model_copy(update=update)


def _withheld(column, *, harvested: bool, shown: bool, certified: bool):
    """`column`, of a withheld table, as `withhold` leaves it; `column` itself where nothing is taken out. With values
    `harvested`, its code list, code scheme and description; else, in what is `shown`, every code but a certified one,
    its code scheme, and its description unless a certified record stated it (`certified`). In what is `shown`, its
    counts and estimates too."""
    update: dict = {}
    if harvested:
        coded = []
        description = None
    else:
        coded = [value for value in column.coded_values if value.source == _CERTIFIED]
        description = column.description if certified else None
    if coded != column.coded_values:
        update["coded_values"] = coded
    if column.code_scheme is not None:
        update["code_scheme"] = None
    if description != column.description:
        update["description"] = description
    if shown:
        update.update({name: None for name in _PROFILE if getattr(column, name) is not None})
    return column.model_copy(update=update) if update else column


# --- direct mode ---------------------------------------------------------------------------------------------------


def _filters_rows(grants: GrantSet) -> bool:
    """Whether `grants` keep any table's rows, or its values, from the request: a row filter, or a table withheld."""
    return bool(grants.row_filters or grants.values_withheld)


def _lookups(snapshot: Snapshot) -> dict[str, set[str | None]]:
    """`lookup_sources` of `snapshot`, and for a snapshot merged from several sources, each source's lookups as that
    source's own snapshot joins them, carried in by the merge (`FederatedSnapshot.lookups`)."""
    sources = lookup_sources(snapshot)
    sources.update({table: set(joined) for table, joined in getattr(snapshot, "lookups", {}).items()})
    return sources


def unjoined_lookups(snapshot: Snapshot) -> list[str]:
    """The tables of `snapshot` holding a lookup-grounded code list whose join it records nowhere, sorted: each is
    withheld whole from a direct-mode request whose grants filter any table's rows (`filtered_scoped`), since the list
    cannot say whose labels it carries. For a snapshot merged from several sources, as each source's own snapshot joins
    them (`FederatedSnapshot.lookups`)."""
    return sorted(table for table, sources in _lookups(snapshot).items() if None in sources)


def _filtered(snapshot: Snapshot, grants: GrantSet) -> Callable[[str], bool]:
    """Whether a direct-mode request under `grants`, which filter some table's rows, is shown nothing enrichment read
    from an object of `snapshot`, the request's whole snapshot: a row filter of the grants names it (`rows_filtered`);
    it is a view whose lineage reaches such a table or cannot be read (`_read_around`); or a lookup-grounded code list
    of it joins an object either of those holds of, or has no join recorded, which cannot say whose labels it carries."""
    lookups = _lookups(snapshot)
    around = _read_around(snapshot, grants)

    def reached(name: str) -> bool:
        return rows_filtered(grants, name) or name in around

    def filtered(name: str) -> bool:
        return reached(name) or any(source is None or reached(source) for source in lookups.get(name, ()))

    return filtered


# `_read_around` of the snapshots requests read lately, by the snapshot and the names the grants filter: the guard is
# asked of each view, the views they read walked and parsed, and every request a role makes reads the one snapshot
# until a swap replaces it. Each entry holds its snapshot, so the key's id is never another snapshot's; few are held,
# so a snapshot a swap replaced is let go once a few requests have read the new one.
_AROUND: OrderedDict[tuple[int, frozenset[str]], tuple[Snapshot, frozenset[str]]] = OrderedDict()
_AROUND_HELD = 8
_AROUND_LOCK = threading.Lock()


def _read_around(snapshot: Snapshot, grants: GrantSet) -> frozenset[str]:
    """The objects of `snapshot` a statement reading that object alone would be refused for, under `grants`, by the
    deciders' own view guard (`views_read_around`): each view whose lineage reaches a table the grants filter, through
    the views it reads too, or cannot be read; and every object where no view's lineage can be read, the snapshot's view
    discovery having failed or no discovery being recorded, so that any object may be a view over a filtered table.
    A snapshot recording none is read as one whose discovery failed: the guard is asked with its inventory unavailable,
    on the one path a failed discovery takes."""
    from mnemiq.sql.views import ViewInventory, inventory_for, views_read_around

    filtered = frozenset({*grants.row_filters, *grants.values_withheld})
    key = (id(snapshot), filtered)
    with _AROUND_LOCK:
        held = _AROUND.get(key)
        if held is not None and held[0] is snapshot:
            _AROUND.move_to_end(key)
            return held[1]
    inventory = inventory_for(snapshot)
    if not inventory.asked:
        inventory = ViewInventory(inventory, available=False, asked=False)
    around = views_read_around(snapshot, set(filtered), inventory)
    with _AROUND_LOCK:
        _AROUND[key] = (snapshot, around)
        _AROUND.move_to_end(key)
        while len(_AROUND) > _AROUND_HELD:
            _AROUND.popitem(last=False)
    return around


def withheld_from(snapshot: Snapshot, grants: GrantSet) -> Callable[[str], bool] | None:
    """Whether a direct-mode request under `grants` is shown nothing enrichment read from a table, worked out from
    `snapshot`, the request's whole snapshot (`_filtered`); None where the grants filter no row and withhold nothing.
    Never from a snapshot `filtered_scoped` returned: scoping takes out the lookup-grounded code lists that say which
    tables carry a filtered table's labels. Retrieval draws its examples only from tables this does not hold of
    (`semantic.retrieval.retrieve`), before it cuts them to its count, and hands it on in the packet, by which the
    metric step's offer leaves out the values of a dimension on such a table (`ContextPacket.withheld`)."""
    return _filtered(snapshot, grants) if _filters_rows(grants) else None


def filtered_scoped(snapshot: Snapshot, grants: GrantSet, *, shown: bool = False) -> Snapshot:
    """`snapshot` as a direct-mode request under `grants` reads it. Enrichment read every row of every table, and of
    every view, past every row filter of the access policy, so each table a row filter of the grants names, each view
    whose lineage reaches one or cannot be read, every object where no view's lineage can be read, and each table whose
    lookup-grounded code list carries their labels (`_filtered`), is read with what enrichment read from its rows taken
    out (`withhold`); in what is `shown`, its counts too. Every other table is the snapshot's own, whatever the grants
    give or filter elsewhere. Values count as harvested unless the snapshot's own record says none were
    (`values_harvested`, of a snapshot made for Superset mode on Oracle); where none were, what is shown keeps what a
    person certified, and the snapshot decided with is `snapshot` itself.

    A request whose grants filter no row and withhold nothing reads `snapshot` itself; it is never changed."""
    if not _filters_rows(grants):
        return snapshot
    # Imported here: `superset.harvested` takes out what its own rule withholds by `withhold`, from this module.
    from mnemiq.superset.harvested import rows_read, values_harvested

    filtered = _filtered(snapshot, grants)
    return withhold(snapshot, lambda name: not filtered(name),
                    harvested=not rows_read(snapshot) or values_harvested(snapshot), shown=shown)

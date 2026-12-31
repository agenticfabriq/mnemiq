"""What a snapshot keeps of the values enrichment read, once every column's level and type are known.

Profiling and grounding read values first: a column's codes, the partitions of a two-valued one, and the names a label
column, a sibling or a lookup table's, gives another column's codes. Which columns are personal is said after, by the
certified records, the operator's metrics and the model, so what was read is settled here, over every column at once:
a name is judged by the column it was read from, which is another column, often of another table.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from functools import cache

from mnemiq.contract import CodedValue, Column, Snapshot
from mnemiq.enrichment.grounding import CORRELATED, LOOKUP, columns_by_table, is_nameless, label_columns
from mnemiq.semantic.values import SENSITIVE_PII

# A measurement is not a controlled vocabulary. A small sample makes one look like the other,
# and "0.7 means the value 0.7" is noise that would compete with real signal in the index.
_MEASURES = frozenset({"ratio", "amount", "count"})
# The one partition of a column that holds none of its values (`partition_label`).
_NO_VALUE = "IS NULL"


def settle_observed_values(snapshot: Snapshot, stated: Mapping[str, Collection[str]]) -> Snapshot:
    """`snapshot` with every value enrichment read taken out that its columns' final levels and types do not let it
    keep. `stated` maps a column's id to the fields a certified record states for it (`apply_certified_set`): codes a
    record states are a person's vocabulary, not observed values, and stay. Never changed itself, and not re-versioned.

    A personal column, by any level it is read under (`Column.pii_levels`), keeps no code and no partition
    that names a value: its observed values ARE the personal data, which its name may not have given away. Profiling is
    the first line of defense (`catalog.py`). A measure keeps no code either, since its values are samples, not a
    vocabulary.

    A name read from a personal label column goes too, whatever the level of the column whose code it names. A code
    named by a sibling stays, bare: it is its own column's value. A code named by a lookup goes with its name: a lookup
    names a key, whose values profiling leaves unread, so the code was there for the name alone. So does one a lookup
    found no name for (`ground_from_lookup`) and the dictionary, laid before, gave none.

    A column the model was asked about and gave no level for (`Column.unclassified`) is personal here, as
    `build_access_policy` reads it: only someone cleared for every level reads it raw, so no value read from it is kept,
    nor a name taken from it. `mnemiq enrich` names such columns. Before the model is asked, a column has no level and
    is not personal yet."""
    personal = {column.id for column in snapshot.columns if _personal(column)}
    vouched = _vouched(snapshot, {column.id for column in snapshot.columns} - personal)
    return snapshot.model_copy(update={
        "columns": [_settled(column, stated.get(column.id, ()), vouched) for column in snapshot.columns]})


def _personal(column: Column) -> bool:
    return bool(column.pii_levels() & SENSITIVE_PII)


def _settled(column: Column, stated: Collection[str], vouched: Callable[[Column, CodedValue], bool]) -> Column:
    """`column` as `settle_observed_values` leaves it; `column` itself where nothing is taken out."""
    update: dict[str, object] = {}
    if "coded_values" not in stated:
        codes = ([] if _personal(column) or column.semantic_type in _MEASURES
                 else list(_with_names_vouched(column, vouched)))
        if codes != column.coded_values:
            update["coded_values"] = codes
            if column.certified_fields is not None:  # what is left is not what a record stated
                update["certified_fields"] = [field for field in column.certified_fields if field != "coded_values"]
    if column.unique_within and _personal(column):
        update["unique_within"] = {label: unique for label, unique in column.unique_within.items()
                                   if label == _NO_VALUE} or None
    return column.model_copy(update=update) if update else column


def _with_names_vouched(column: Column, vouched: Callable[[Column, CodedValue], bool]) -> Iterable[CodedValue]:
    for value in column.coded_values:
        if is_nameless(value):
            continue
        if value.source not in (CORRELATED, LOOKUP) or vouched(column, value):
            yield value
        elif value.source == CORRELATED:
            yield CodedValue(code=value.code)


def _vouched(snapshot: Snapshot, open_ids: set[str]) -> Callable[[Column, CodedValue], bool]:
    """Whether a name read from a label column was read from one of `open_ids`, the snapshot's columns that are not
    personal.

    It could have been read from a sibling, or from a table a join recorded for its column leads to. Where there is no
    such column it is not vouched for: a lookup's join is what says whose rows its names are from, too
    (`semantic.withheld.lookup_sources`), so no name stays once its own is recorded no more. A name says which of them
    it was read from (`CodedValue.read_from`); one an earlier engine stored does not, so each of them is asked.

    A column with a join of its own is named across that one or not at all (`ground_from_lookup`), which is asked here
    too: a record or a metrics file can lay that join after the names were read across a key of several columns. It is
    asked by the label's table, since a name does not say which join it was read across. A join laid by hand is matched
    whatever case it spells a name in."""
    by_table = columns_by_table(snapshot)
    parents: dict[tuple[str, str], list[tuple[str, str]]] = {}
    alone: dict[tuple[str, str], set[str]] = {}  # the tables a join of its own leads a column to
    for relationship in snapshot.relationships:
        for key in relationship.join_keys:
            parents.setdefault((relationship.from_, key.left), []).append((relationship.to, key.right))
            if len(relationship.join_keys) == 1:
                alone.setdefault((relationship.from_.casefold(), key.left.casefold()), set()).add(
                    relationship.to.casefold())
    table_of = {column.id: column.object_id.casefold() for column in snapshot.columns}

    @cache
    def could_be_from(table: str, name: str, source: str) -> frozenset[str]:
        if source == CORRELATED:
            return frozenset(label.id for label in label_columns(by_table[table], name))
        return frozenset(label.id for parent, key in parents.get((table, name), ())
                         for label in label_columns(by_table.get(parent, []), key))

    def vouched(column: Column, value: CodedValue) -> bool:
        labels = could_be_from(column.object_id, column.name, value.source)
        if value.read_from is not None:
            labels &= {value.read_from}
            key = (column.object_id.casefold(), column.name.casefold())
            if value.source == LOOKUP and key in alone and table_of.get(value.read_from) not in alone[key]:
                return False
        return bool(labels) and labels <= open_ids

    return vouched

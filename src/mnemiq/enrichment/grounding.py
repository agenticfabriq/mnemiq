from __future__ import annotations

import logging

from mnemiq.catalog import is_key_like
from mnemiq.contract import CodedValue, Column, JoinKey, Relationship, Snapshot
from mnemiq.enrichment.pipeline import content_version
from mnemiq.enrichment.profiling import source_count
from mnemiq.enrichment.statistics import estimated_tables
from mnemiq.sql.quoting import named

logger = logging.getLogger(__name__)

# Positive allowlist for "label" columns. Deliberately NOT is_sensitive_name, which excludes
# the very `*_name`/`name` columns a lookup/correlated label lives in (language.name,
# status_name). This admits those while never reading arbitrary (possibly-PII) columns.
_LABEL_TOKENS = ("name", "title", "label", "desc")

# Where a meaning was read, as `CodedValue.source` names it: a sibling label column, or a lookup table's.
CORRELATED, LOOKUP = "correlated", "lookup"


class Meanings(dict):
    """A column's codes to their meanings, as a plain dict compares; `read_from`: the id of the label column they were
    read from, which decides whether they may be kept (`observed.settle_observed_values`). A lookup's code can have no
    meaning (None): one the dictionary may still name (`apply_dictionary`), and which goes if it does not."""

    def __init__(self, meanings: dict[str, str | None], read_from: str | None):
        super().__init__(meanings)
        self.read_from = read_from


def _label_like(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _LABEL_TOKENS)


def columns_by_table(snapshot: Snapshot) -> dict[str, list[Column]]:
    by_table: dict[str, list[Column]] = {}
    for col in snapshot.columns:
        by_table.setdefault(col.object_id, []).append(col)
    return by_table


def label_columns(columns: list[Column], key: str) -> list[Column]:
    """The columns of a table, given as `columns`, that could say what the values of its column `key` mean."""
    return [c for c in columns if c.name != key and _label_like(c.name) and not is_key_like(c.name)]


def _is_functional(adapter, table: str, c: str, d: str) -> bool:
    """Each non-null C value maps to exactly one D value."""
    code, label, from_ = named(adapter, c), named(adapter, d), named(adapter, table)
    rows = adapter.execute(
        f'SELECT {code}, {source_count(adapter)}(DISTINCT {label}) FROM {from_} '
        f'WHERE {code} IS NOT NULL GROUP BY {code}'
    )
    return bool(rows) and all(r[1] == 1 for r in rows)


def _safe_functional(adapter, table: str, c: str, d: str) -> bool:
    try:
        return _is_functional(adapter, table, c, d)
    except Exception as exc:
        logger.warning("FD check failed for %s.%s~%s: %s", table, c, d, exc)
        return False


def ground_from_correlated(adapter, snapshot: Snapshot) -> dict[str, Meanings]:
    """Ground a coded column from a sibling label column it functionally determines."""
    out: dict[str, Meanings] = {}
    estimated = estimated_tables(snapshot)
    for table, cols in columns_by_table(snapshot).items():
        if table in estimated:
            continue  # profiled from the source's statistics: checking a label sibling would read its rows
        for col in cols:
            if not col.coded_values:
                continue
            functional = [d for d in label_columns(cols, col.name)
                          if _safe_functional(adapter, table, col.name, d.name)]
            if len(functional) != 1:
                continue  # zero or ambiguous -> ground nothing
            d = functional[0]
            try:
                code, label, from_ = named(adapter, col.name), named(adapter, d.name), named(adapter, table)
                pairs = adapter.execute(
                    f'SELECT DISTINCT {code}, {label} FROM {from_} '
                    f'WHERE {code} IS NOT NULL AND {label} IS NOT NULL'
                )
            except Exception as exc:
                logger.warning("correlated grounding failed for %s.%s: %s", table, col.name, exc)
                continue
            mapping = {str(code): str(label) for code, label in pairs if str(label) != ""}
            if mapping:
                out[col.id] = Meanings(mapping, read_from=d.id)
    return out


_CODE_MAX_DISTINCT = 25  # keep parity with profiling.profile_table


def _has_a_code_of_two_labels(adapter, rel: Relationship, key: JoinKey, label: Column) -> bool:
    """Whether some code the child holds in its column of `key` is held by parent rows of different labels, no label
    being one of them: that column does not then say which row, or which label, is meant without the key's others. A
    row labelled with empty text and one with no label differ here, so such a code leaves its column unnamed.

    Asked of the parent, each row once: joined on one column of its key, it repeats for each row of the child. `IN`
    compares by the parent's column, as the reference does, so codes the child takes for one and the parent does not are
    each asked for; and SQLite reads the child once for it, where `EXISTS` read it again for each row of the parent."""
    count = source_count(adapter)
    left, right, shown = named(adapter, key.left), named(adapter, key.right), named(adapter, label.name)
    return bool(adapter.execute(
        f'SELECT u.{right} FROM {named(adapter, rel.to)} u '
        f'WHERE u.{right} IN (SELECT t.{left} FROM {named(adapter, rel.from_)} t) '
        f'GROUP BY u.{right} HAVING {count}(DISTINCT u.{shown}) > 1 OR {count}(u.{shown}) < {count}(*) '
        f'AND {count}(u.{shown}) > 0'
    ))


def ground_from_lookup(adapter, snapshot: Snapshot,
                       unread: set[tuple[str, str]] | None = None) -> dict[str, Meanings]:
    """Ground a low-cardinality FK child column from its dimension table's label column.

    `unread` is given for a merged snapshot (`accumulate.ground_across_subsets`). Each read the source did not answer is
    added to it, as the ids of the child column and the label column ("" where that label names none of its codes); and
    a child is counted again before its names are read, since the run that profiled it may be an earlier one, and a key
    grown since is no vocabulary.

    A child row's parent is the one that matches on every column of the key. A column names its codes only where each
    has one label, whichever parent row holds it: of a key of several columns, one often says nothing without the
    others (`owner` 1 is a desk of each tenant), and a join a record laid may be on a column its parent repeats. One
    code with two labels leaves every code of the column without a name. No column of the key is taken for its label,
    and a column with a join of its own is named across that one or not at all.

    Independent of the structural code-harvest: FK children are excluded from harvesting
    (they are keys), so this is where dimension codes (film.language_id -> language.name)
    actually get grounded.
    """
    by_id = {(c.object_id, c.name): c for c in snapshot.columns}
    by_table = columns_by_table(snapshot)
    out: dict[str, Meanings] = {}
    codes: dict[str, dict[str, None]] = {}  # each column's codes, by whichever of its joins found them
    # By the child column, the label column and the parent column the codes are matched on: the labels found to give one
    # of the codes two, which is so across every join by that parent column, and the reads the source did not answer.
    two_labels: set[tuple[str, str, str]] = set()
    missed: set[tuple[str, str, str]] = set()

    estimated = estimated_tables(snapshot)
    alone = {(rel.from_, rel.join_keys[0].left) for rel in snapshot.relationships if len(rel.join_keys) == 1}
    for rel in snapshot.relationships:
        if rel.from_ in estimated or rel.to in estimated:
            continue  # a table profiled from the source's statistics: the join would read its rows
        # Whatever their case: SQLite reports a key's parent column as the reference spells it.
        key_columns = {jk.right.casefold() for jk in rel.join_keys}
        for jk in rel.join_keys:
            child = by_id.get((rel.from_, jk.left))
            if child is None or not child.distinct_count:
                continue
            if not (0 < child.distinct_count <= _CODE_MAX_DISTINCT):
                continue
            label_like = [c for c in label_columns(by_table.get(rel.to, []), jk.right)
                          if c.name.casefold() != jk.right.casefold()]
            labels = [c for c in label_like if c.name.casefold() not in key_columns]
            if len(labels or label_like) != 1:
                continue  # no clear label, or ambiguous -> skip
            label = (labels or label_like)[0]
            several = len(rel.join_keys) > 1
            nameless = several and (not labels or (rel.from_, jk.left) in alone)
            try:
                right, shown, left = named(adapter, jk.right), named(adapter, label.name), named(adapter, jk.left)
                child_table, lookup_table = named(adapter, rel.from_), named(adapter, rel.to)
                if unread is not None:
                    ((distinct,),) = adapter.execute(
                        f'SELECT {source_count(adapter)}(DISTINCT {left}) FROM {child_table}')
                    if distinct > _CODE_MAX_DISTINCT:
                        continue
                # The parent's column first, whose collation SQLite then compares by, as it does for the reference.
                matched = " AND ".join(
                    f'u.{named(adapter, k.right)} = t.{named(adapter, k.left)}' for k in rel.join_keys)
                joined = f'FROM {child_table} t JOIN {lookup_table} u ON {matched} WHERE t.{left} IS NOT NULL'
                if several and not nameless and _has_a_code_of_two_labels(adapter, rel, jk, label):
                    two_labels.add((child.id, label.id, jk.right.casefold()))
                    nameless = True
                if nameless:
                    pairs = [(code, None) for code, in adapter.execute(f'SELECT DISTINCT u.{right} {joined}')]
                else:
                    pairs = adapter.execute(f'SELECT DISTINCT u.{right}, u.{shown} {joined}')
            except Exception as exc:
                logger.warning("lookup grounding failed for %s.%s: %s", rel.from_, jk.left, exc)
                missed.add((child.id, "" if nameless else label.id, jk.right.casefold()))
                continue
            labels_of: dict[str, set[str | None]] = {}
            for code, lbl in pairs:
                labels_of.setdefault(str(code), set()).add(str(lbl) if lbl is not None and str(lbl) != "" else None)
            single = all(len(found) == 1 for found in labels_of.values())
            names = {code: next(iter(found)) if single else None for code, found in labels_of.items()}
            codes.setdefault(child.id, {}).update(dict.fromkeys(names))
            if any(names.values()):
                out[child.id] = Meanings(names, read_from=label.id)
    if unread is not None:
        unread |= {(column, "" if (column, label_id, key) in two_labels else label_id) for column, label_id, key in missed}
    for column, found in codes.items():
        given = out.get(column, Meanings({}, read_from=None))
        out[column] = Meanings({**found, **given}, read_from=given.read_from)
    return {column: meanings for column, meanings in out.items() if meanings}


def read_values(meanings: Meanings, source: str) -> dict[str, CodedValue]:
    """`meanings` as the coded values a column holds, each saying where its meaning was read."""
    return {code: CodedValue(code=code, meaning=meaning, source=source,
                             read_from=meanings.read_from if meaning is not None else None)
            for code, meaning in meanings.items()}


def is_nameless(value: CodedValue) -> bool:
    """Whether a lookup found this code of a key and no name for it. It is held for the dictionary alone: a key's values
    are read only to be named, so it is sent to no model and kept in no settled snapshot."""
    return value.source == LOOKUP and value.meaning is None


def ontology_meanings(snapshot: Snapshot, records) -> dict[str, dict[str, str]]:
    """notation -> pref_label for bound columns' harvested codes.

    Takes no adapter: binding already did the database work, so this is a pure lookup. Only
    columns that actually harvested a vocabulary can be filled -- a large code system arrives
    with no coded_values at all, and is served by the concept index at question time instead.
    """
    by_scheme = {
        s.id: {c.notation.strip().casefold(): c.pref_label for c in s.concepts}
        for s in records.schemes
    }
    out: dict[str, dict[str, str]] = {}
    for col in snapshot.columns:
        if col.code_scheme is None or not col.coded_values:
            continue
        table = by_scheme.get(col.code_scheme.id, {})
        mapping = {
            cv.code: table[cv.code.strip().casefold()]
            for cv in col.coded_values
            if cv.code.strip().casefold() in table
        }
        if mapping:
            out[col.id] = mapping
    return out


def apply_dictionary(snapshot: Snapshot, dictionary) -> Snapshot:
    """Overlay operator meanings + column descriptions. Highest precedence. Not re-versioned."""
    entries = dictionary.columns
    known = {c.id for c in snapshot.columns}
    for col_id in entries:
        if col_id not in known:
            logger.warning("dictionary column %r not in schema; skipped", col_id)

    new_cols = []
    for col in snapshot.columns:
        entry = entries.get(col.id)
        if entry is None:
            new_cols.append(col)
            continue
        coded = [
            CodedValue(code=cv.code, meaning=entry.codes[cv.code], source="dictionary")
            if cv.code in entry.codes else cv
            for cv in col.coded_values
        ]
        new_cols.append(col.model_copy(update={
            "coded_values": coded,
            "description": entry.description or col.description,
        }))
    return snapshot.model_copy(update={"columns": new_cols}, deep=True)


def _safe(fn, adapter, snapshot) -> dict[str, dict[str, str]]:
    try:
        return fn(adapter, snapshot)
    except Exception as exc:
        logger.warning("%s failed; skipped: %s", getattr(fn, "__name__", fn), exc)
        return {}


def ground_codes(adapter, snapshot: Snapshot, dictionary=None, ontology=None) -> Snapshot:
    """Fill CodedValue.meaning: ontology < correlated < lookup < operator dictionary.

    Ontology is the floor, not a competitor: an external standard describes the world, while a
    correlated/lookup label describes THIS database, so the database wins wherever it speaks.
    Seeding the merge map first and letting the in-DB sources overwrite IS that precedence.
    """
    onto: dict[str, dict[str, str]] = {}
    if ontology is not None:
        from mnemiq.ontology.binder import bind_schemes

        snapshot = bind_schemes(adapter, snapshot, ontology)
        try:
            onto = ontology_meanings(snapshot, ontology)
        except Exception as exc:
            logger.warning("ontology grounding failed; skipped: %s", exc)

    corr = _safe(ground_from_correlated, adapter, snapshot)
    look = _safe(ground_from_lookup, adapter, snapshot)

    # column_id -> {code: its value as grounded}; later sources overwrite earlier ones
    merged: dict[str, dict[str, CodedValue]] = {}
    for col_id, m in onto.items():
        merged.setdefault(col_id, {}).update(
            {k: CodedValue(code=k, meaning=v, source="ontology") for k, v in m.items()})
    held = {col.id: {cv.code for cv in col.coded_values} for col in snapshot.columns}
    for source, found in ((CORRELATED, corr), (LOOKUP, look)):
        for col_id, m in found.items():
            codes = merged.setdefault(col_id, {})
            codes.update({code: value for code, value in read_values(m, source).items()
                          if value.meaning is not None or code not in codes and code not in held[col_id]})

    new_cols = []
    for col in snapshot.columns:
        grounded = merged.get(col.id)
        if not grounded:
            new_cols.append(col)
            continue
        existing = {cv.code: cv for cv in col.coded_values}
        codes = list(existing) + [c for c in grounded if c not in existing]  # preserve order
        coded = [grounded.get(code) or existing[code] for code in codes]
        new_cols.append(col.model_copy(update={"coded_values": coded}))

    grounded_snap = snapshot.model_copy(update={"columns": new_cols}, deep=True)
    if dictionary is not None:
        grounded_snap = apply_dictionary(grounded_snap, dictionary)
    grounded_snap.version = content_version(grounded_snap)
    return grounded_snap

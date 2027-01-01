from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from sqlglot import exp

from mnemiq.contract import Column, Snapshot
from mnemiq.semantic.values import shown
from mnemiq.sql.identifiers import resolve
from mnemiq.sql.policy import AccessPolicy
from mnemiq.sql.reserved_words import BARE_TABLE_UNSAFE, RESERVED


_BARE_IDENT = re.compile(r"[a-z_][a-z0-9_]*")
_PLAIN_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass
class SchemaCard:
    object_id: str
    text: str


def render_facts_block(tf) -> str:
    """The grain/gotchas/measures/time block attached to a card AFTER retrieval. Kept OUT of
    the retrieval index (build_index embeds the lean card) so facts never perturb top-k."""
    lines: list[str] = []
    if tf.grain:
        lines.append(f"GRAIN: {tf.grain}")
    if tf.gotchas:
        lines.append("GOTCHAS:")
        lines.extend(f"- {g}" for g in tf.gotchas)
    if tf.canonical_measures:
        # By name, as the snapshot's version reads them: two orders of the same measures are one version, so one prompt.
        measures = "; ".join(f"{n} = {e}" for n, e in sorted(tf.canonical_measures.items()))
        lines.append(f"MEASURES: {measures}")
    if tf.default_time_column:
        lines.append(f"DEFAULT TIME COLUMN: {tf.default_time_column}")
    return "\n".join(lines)


def _levels_shown(column: Column) -> list[str]:
    """The personal-data levels a card gives a column. One nothing classified is called that: it takes every level's
    clearance to read, and is not said to hold health data, or anything else, for it."""
    if column.unclassified:
        return [*sorted(level for level in set(column.dimension_pii_levels) if level != "none"), "unclassified"]
    return sorted(column.pii_levels())


def business_names(column: Column) -> list[str]:
    """What a company's own data dictionary calls `column`, as its card shows them and the fitter reads them: each as
    written, less the blanks around it, each run of space inside it one space, and a blank one left out, since the
    empty name is in every question.

    One space for any run of space (`str.split` reads every Unicode space as one, line and paragraph separators
    among them), because a name sits inside one line: the card's line for its column, and in the DDL form a comment
    that ends at the line's end, so a line break inside a name would set its tail, and a masked column's mask note,
    outside the comment, inside `CREATE TABLE`. The column's own `names` keep the record's text as written."""
    return [shown for shown in (" ".join(name.split()) for name in column.names) if shown]


def build_cards(snapshot: Snapshot, policy: AccessPolicy | None = None,
                style: str = "cards",
                describe: Callable[[str, str], bool] | None = None,
                dialect: str | None = None,
                comment: Callable[[str, str], bool] | None = None) -> list[SchemaCard]:
    """One self-sufficient card per table: what it is, what it holds, how it joins.

    This is the retrieval unit -- indexed, matched, and later read by the agent to write
    SQL -- so everything needed to use the table has to be on it.

    `policy` scopes the card to one identity (M4). Without it the card is what it always was: the
    enrich-time, identity-independent unit that gets embedded and indexed. **A card served to a
    caller must be rendered WITH a policy** -- a denied column is omitted outright, its business
    names with it, and a masked one keeps its name, type and business names while losing everything
    derived from the data (description, coded values, code scheme, the entirely-null note). A
    relationship is shown only when the identity is granted both of its tables and denied neither
    key column, since the line names all of them (M142).

    A column's business names (`business_names`) follow its type in brackets, before anything else
    on its line: `- CLAIM_AMOUNT (NUMBER) [청구액, Claim amount] Amount claimed`. They ride in the
    unscoped card too, the one `build_index` embeds, so a table's embedding carries the words its
    business uses. It is the embedding that can match a question attaching a particle to a name
    (`청구액은`): the full-text match reads that as a word other than `청구액`.

    Redaction lives here, in the renderer, rather than in a pass over rendered text: parsing this
    format back apart would be a second implementation of the card vocabulary, free to drift from
    the one that writes it. Registers M7 and D52 are what that costs.

    `style="ddl"` re-spells the finished card as `CREATE TABLE` for a generator that was
    fine-tuned on DDL. It is deliberately NOT the default and NOT what `build_index`
    embeds: the indexed card must stay the form top-k was measured on.

    `describe(table, column)` chooses which columns keep their description (M127); without it,
    every column does. Only the description is withheld: the name, type, coded values and the
    entirely-null note stay, so a column the window had no room to explain can still be found
    and used. `mnemiq.semantic.fit` is its caller.

    `style="bare"` is the smallest form a writer can use: `CREATE TABLE` with names, types and keys. It leaves out
    everything enrichment wrote and a column's business names, and keeps what governs, the mask note. `dialect` spells
    its names; see `_bare_name`.
    """
    columns: dict[str, list[Column]] = {}
    for column in snapshot.columns:
        columns.setdefault(column.object_id, []).append(column)

    def join_visible(rel) -> bool:
        # A join names the other table and both key columns, so it is shown only to an identity
        # granted both tables and denied neither key. Keys are bare column names as enrichment
        # writes them, the left one `from_`'s and the right one `to`'s; a name may contain a dot.
        if policy is None:
            return True
        if not (policy.names(rel.from_) and policy.names(rel.to)):
            return False
        return not any(policy.denies(rel.from_, k.left) or policy.denies(rel.to, k.right)
                       for k in rel.join_keys)

    joins: dict[str, list[str]] = {}
    keyed: dict[str, list] = {}
    for rel in snapshot.relationships:
        if not join_visible(rel):
            continue
        keyed.setdefault(rel.from_, []).append(rel)
        keys = ", ".join(f"{k.left} = {k.right}" for k in rel.join_keys)
        line = f"- joins {rel.to} ({rel.cardinality}{': ' + keys if keys else ''})"
        joins.setdefault(rel.from_, []).append(line)

    tables = [b.object_id for b in snapshot.source_bindings] or list(columns)
    table_comments = {b.object_id: b.comment for b in snapshot.source_bindings if b.comment}

    # A comment is free text a person wrote: it can name or describe any table or column in the schema, and nothing
    # recorded bounds it (a join list can be empty because discovery failed, or a federated merge dropped it). So a
    # comment, a table's or a column's, is shown only to an identity that may name every table here and is denied or
    # masked no column; any denied or masked entry at all withholds them, the safe reading of an entry this snapshot
    # may not hold. Unscoped (the indexed card), every comment is shown.
    # Every table by its exact id, as retrieval serves cards (`object_id IN` the grants), never by the case fold
    # `policy.names` uses for joins: `orders` and a quoted `Orders` are two tables, and a grant on one is not the other.
    comments_shown = policy is None or (not policy.denied and not policy.masked
                                        and (policy.visible is None or set(tables) <= policy.visible))

    cards: list[SchemaCard] = []
    for table in tables:
        lines = [f"TABLE {table}"]
        if table_comments.get(table) and comments_shown:
            lines.append(f"COMMENT: {table_comments[table]}")
        lines.append("COLUMNS:")
        ddl: list[tuple[str, str, str]] = []   # (name, data_type, trailing note)
        bare: list[tuple[str, str, str]] = []  # the same, whose only note is the mask
        for column in columns.get(table, []):
            if policy is not None and (table, column.name) in policy.denied:
                continue  # not merely unreadable: the identity is not told it exists
            masked = policy is not None and (table, column.name) in policy.masked
            parts = [f"- {column.name} ({column.data_type or 'unknown'}"]
            if column.semantic_type:
                parts.append(f", {column.semantic_type}")
            for level in _levels_shown(column):
                parts.append(f", {level}")
            parts.append(")")

            line = "".join(parts)
            names = business_names(column)
            # What the business calls the column. A name, as the column's own is, and not read from its values, so a
            # masked column keeps it too.
            bracketed = f"[{', '.join(names)}]" if names else ""
            if bracketed:
                line += f" {bracketed}"
            if masked:
                # Nameable, not readable. Everything below this point is derived from the values.
                mask = "MASKED for this identity: do not select or filter on it."
                lines.append(f"{line} {mask}")
                ddl.append((column.name, column.data_type or "text",
                            f"{bracketed} {mask}" if bracketed else mask))
                bare.append((column.name, column.data_type or "text", mask))  # what governs, never the names
                continue
            if column.comment and comments_shown and (comment is None or comment(table, column.name)):
                # The database's own text, before the model's: a person wrote it.
                line += f" (database comment: {column.comment})"
            if column.description and (describe is None or describe(table, column.name)):
                line += f" {column.description}"
            if (
                column.row_count is not None
                and column.row_count > 0
                and column.null_count == column.row_count
            ):
                # The Plan 08 eval's dominant failure: a confident description of an empty
                # column reads as an invitation to use it. Outrank the description.
                line += (
                    " ENTIRELY NULL in this source: every value is missing;"
                    " do not count, filter, join or aggregate on this column."
                )
            if column.coded_values:
                codes = "; ".join(
                    f"{shown(cv.code)} = {cv.meaning}" if cv.meaning else shown(cv.code)
                    for cv in column.coded_values
                )
                line += f" Values: {codes}"
            if column.code_scheme:
                line += f" Codes from {column.code_scheme.label}."
            lines.append(line)
            # The DDL form is built from the SAME fields in the SAME redaction branch, never by
            # parsing `line` back apart. A column name may itself contain parentheses --
            # `Enrollment (K-12)` is a real mini-dev column -- so any split of the rendered
            # prose lands in the wrong place, which is the drift the docstring above warns of.
            # Include the parenthesised annotations, not just the trailing prose. Slicing
            # past `"".join(parts)` dropped semantic_type and pii_level, so a column the
            # cards form labels `(text, identifier, high)` reached a ddl-style generator
            # with no PII marker at all.
            annotations = ", ".join(
                a for a in (column.semantic_type, *_levels_shown(column)) if a)
            prose = line[len("".join(parts)):].strip()
            ddl.append((column.name, column.data_type or "text",
                        "; ".join(x for x in (annotations, prose) if x)))
            bare.append((column.name, column.data_type or "text", ""))

        if table in joins:
            lines.append("RELATIONSHIPS:")
            lines.extend(joins[table])

        if style == "bare":
            text = _render_bare(table, bare, keyed.get(table, []), dialect)
        elif style == "ddl":
            text = _render_ddl(table, ddl, joins.get(table, []))
        else:
            text = "\n".join(lines)
        cards.append(SchemaCard(object_id=table, text=text))
    return cards


def card_says(snapshot: Snapshot) -> dict[str, set[tuple[str, ...]]]:
    """What each table's unscoped card says, as `build_cards` writes it, in pieces: each name, value, sentence and join
    that a text written from the card could repeat. Two cards are compared by it (`enrichment.accumulate`), since their
    lines cannot be: a code that gains its name changes the line of a column that says all it said.

    A level, a type and a count are on a card and are not here. None is a name or a value, and who may read a column is
    asked of its level as it is. What `build_cards` comes to write beside these belongs here too."""
    says: dict[str, set[tuple[str, ...]]] = {binding.object_id: set() for binding in snapshot.source_bindings}
    for binding in snapshot.source_bindings:
        if binding.comment:
            says[binding.object_id].add(("comment", binding.comment))
    for column in snapshot.columns:
        name, of = column.name, says.setdefault(column.object_id, set())
        of.add(("column", name))
        of.update(("called", name, called) for called in business_names(column))
        of.update((kind, name, text) for kind, text in (
            ("comment", column.comment), ("description", column.description),
            ("scheme", column.code_scheme.label if column.code_scheme else None)) if text)
        for value in column.coded_values:
            of.add(("code", name, value.code))
            if value.meaning:
                of.add(("meaning", name, value.code, value.meaning))
    for relationship in snapshot.relationships:
        of = says.setdefault(relationship.from_, set())
        of.add(("joins", relationship.to))
        of.update(("key", relationship.to, key.left, key.right) for key in relationship.join_keys)
    return says


def _render_ddl(table: str, cols: list[tuple[str, str, str]], rels: list[str]) -> str:
    """The same card, spelled as `CREATE TABLE`, from the structured columns.

    A text-to-SQL model fine-tuned on DDL is sensitive to the SHAPE of its schema input, not
    only its content: Arctic-Text2SQL-R1 scored 50.5% on mini-dev through its own
    DDL-and-examples prompt and 35.7% on identical content through the `TABLE/COLUMNS:` form,
    with retrieval, dialect and decoding each ruled out as the cause.

    Callers pass what the redaction loop already decided -- a denied column never arrives, a
    masked one arrives carrying its mask note -- so this re-spells and decides nothing.
    """
    if not cols:
        return f"CREATE TABLE {table} (\n);"
    body = "\n".join(
        f"    {name if _BARE_IDENT.fullmatch(name) else chr(34) + name + chr(34)} {dtype}"
        + ("," if i < len(cols) - 1 else "")
        + (f"  -- {note}" if note else "")
        for i, (name, dtype, note) in enumerate(cols))
    out = f"CREATE TABLE {table} (\n{body}\n);"
    if rels:
        out += "\n-- " + "\n-- ".join(r.lstrip("- ") for r in rels)
    return out


def _bare_table(name: str, dialect: str | None) -> str:
    """A table's object id as a model should copy it. A dotted one is left as written: it may be a qualified name or
    one name holding a dot, and the id alone cannot say which."""
    return name if "." in name else _bare_name(name, dialect)


def _bare_name(name: str, dialect: str | None) -> str:
    """`name` as a model should copy it: quoted only where the plain spelling would not reach it on this engine,
    because it is not a plain word, is a word the engine reserves, or folds to another name. An engine with no list of
    its own takes every list, since a needless quote costs nothing and a missing one makes the statement a syntax error."""
    lists = [frozenset(words) for words in (RESERVED.get((dialect or "").lower()),
                                            BARE_TABLE_UNSAFE.get((dialect or "").lower())) if words]
    if not lists:
        lists = [*RESERVED.values(), *BARE_TABLE_UNSAFE.values()]
    if (_PLAIN_IDENT.fullmatch(name) and not any(name.casefold() in words for words in lists)
            and resolve(name, quoted=False, dialect=dialect) == resolve(name, quoted=True, dialect=dialect)):
        return name
    return exp.to_identifier(name, quoted=True).sql(dialect=dialect)


def _render_bare(table: str, cols: list[tuple[str, str, str]], rels: list, dialect: str | None) -> str:
    """The card as a plain `CREATE TABLE`. A relationship inferred from names is spelled as a key too: to the writer
    both say how the tables join, and the prompt is not a claim about the source's constraints."""
    items = [(f"    {_bare_name(name, dialect)} {dtype}", note) for name, dtype, note in cols]
    for rel in rels:
        if rel.join_keys:
            left = ", ".join(_bare_name(k.left, dialect) for k in rel.join_keys)
            right = ", ".join(_bare_name(k.right, dialect) for k in rel.join_keys)
            items.append((f"    FOREIGN KEY ({left}) REFERENCES {_bare_table(rel.to, dialect)} ({right})", ""))
    body = "\n".join(text + ("," if i < len(items) - 1 else "") + (f"  -- {note}" if note else "")
                     for i, (text, note) in enumerate(items))
    name = _bare_table(table, dialect)
    out = f"CREATE TABLE {name} (\n{body}\n);" if body else f"CREATE TABLE {name} (\n);"
    named = [f"-- joins {_bare_table(rel.to, dialect)}" for rel in rels if not rel.join_keys]
    return "\n".join([out, *named])

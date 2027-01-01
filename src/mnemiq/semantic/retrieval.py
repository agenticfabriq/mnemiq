from __future__ import annotations

import functools
import json
import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import duckdb

from mnemiq.authz.grants import AuthzProvider, GrantSet
from mnemiq.contract import (
    Column, Definition, Dimension, Example, HistoryTurn, IdentityContext, Metric,
    TableFacts,
)
from mnemiq.llm.embeddings import Embedder
from mnemiq.semantic.cards import render_facts_block
from mnemiq.semantic.embedding_width import refuse_if_mismatched
from mnemiq.semantic.glossary import select_definitions
from mnemiq.semantic.measures import (
    certified_dimension_ids,
    certified_metric_ids,
    expression_reads_raw,
    read_raw,
    select_dimensions,
    select_metrics,
)
from mnemiq.sql.identifiers import ascii_lower
from mnemiq.store.bootstrap import on_a_store_cursor

logger = logging.getLogger(__name__)

_RRF_K = 60  # the standard RRF constant (reciprocal-rank blending)


@dataclass
class RetrievedCard:
    object_id: str
    card: str
    score: float


@dataclass(frozen=True)
class ResolvedConcept:
    """A candidate code for the asked question, on a scheme-bound column."""
    column_id: str
    scheme_label: str
    notation: str
    label: str


@dataclass
class ContextPacket:
    question: str
    cards: list[RetrievedCard]
    grant_fingerprint: str
    enrichment_version: str | None
    definitions: list[Definition] = field(default_factory=list)
    # Certified metrics and dimensions over the tables in `cards`. They rode in the snapshot and
    # were read by nothing until this; see `semantic.measures` for why they are selected by table
    # rather than by the words of the question.
    metrics: list[Metric] = field(default_factory=list)
    # The ids among `metrics` a certified record supplied; every other is imported, and the prompt says so.
    certified_metrics: frozenset[str] = field(default_factory=frozenset)
    certified_dimensions: frozenset[str] = field(default_factory=frozenset)  # likewise, for `dimensions`
    dimensions: list[Dimension] = field(default_factory=list)
    concepts: list[ResolvedConcept] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)  # Plan 08 seam; filled by retrieve()
    # The approved corrections for closely related questions, none unless the deployment shows them. Never among `examples`.
    corrections: list[Example] = field(default_factory=list)
    # Prior turns, already scoped to this identity's authorization boundary by the caller.
    history: list[HistoryTurn] = field(default_factory=list)
    # (sent, described) when `mnemiq.semantic.fit` withheld column descriptions to fit the window
    # (M127); None when every card is as retrieval rendered it.
    descriptions: tuple[int, int] | None = None
    # In direct mode, whether the request is shown nothing enrichment read from a table's rows, as `retrieve` was handed
    # it (`semantic.withheld.withheld_from`, worked out from the request's whole snapshot); None where nothing is. Not
    # prompt text: read where harvested values reach the model from outside the snapshot, the examples retrieved here
    # and the values the metric step is offered (`metrics.offer.build_offer`), so both read the one predicate. Required,
    # with no default: None reads as nothing withheld, so every packet built says so itself, never by leaving it out.
    withheld: Callable[[str], bool] | None = field(kw_only=True, repr=False, compare=False)


def _rank(rows: list[tuple[str, float]]) -> dict[str, int]:
    return {object_id: rank for rank, (object_id, _score) in enumerate(rows, start=1)}


def _attach_facts(cards: list[RetrievedCard], table_facts: Sequence[TableFacts],
                  card_style: str = "cards", *, grants, columns: Sequence[Column],
                  relationships) -> None:
    """Attach each retrieved table's structural-facts block. Facts live here, NOT in the
    indexed card, so they never perturb retrieval top-k.

    Where the block goes depends on the card form. Splicing after the first line is right
    for `TABLE x` and WRONG for `CREATE TABLE x (` -- it drops `GRAIN:`/`GOTCHAS:` between
    the header and the first column and hands the generator malformed DDL, which is the one
    thing the ddl form exists to avoid. In ddl style the block follows the closing paren,
    commented, so it is legal SQL either way.

    `relationships` is required, and None means unknown: a fact with no dependencies recorded
    is shown only to an identity holding every related table, which cannot be established
    without them (M143). A default of none would show such facts wherever a caller forgot.

    The bare form takes no block: it holds names, types and keys alone.
    """
    if card_style == "bare":
        return
    by_id = {tf.object_id: tf for tf in table_facts}
    for c in cards:
        tf = by_id.get(c.object_id)
        block = (render_facts_block(_scoped_facts(tf, grants, columns, relationships))
                 if tf else "")
        if not block:
            continue
        if card_style == "ddl":
            commented = "\n".join(f"-- {line}" if line else "--" for line in block.split("\n"))
            c.card = f"{c.card}\n{commented}"
            continue
        head, _, rest = c.card.partition("\n")
        c.card = f"{head}\n{block}\n{rest}" if rest else f"{head}\n{block}"


def known_relationships(snapshot):
    """The snapshot's relationships, or None where they are not known. A merged federated
    snapshot carries none -- `merge_snapshots` does not merge them -- and its empty list would
    read as "no related tables", showing a fact with no dependencies recorded to an identity
    that does not hold one (review gate, M143)."""
    if snapshot is None or getattr(snapshot, "registry", None):
        return None
    return snapshot.relationships


def _reads_unnamed_columns(ast) -> bool:
    """Does the query read columns it never names: a star in a projection (`*`, `o.*`, with or
    without EXCLUDE), DuckDB's `COLUMNS(...)`, or a table or alias used as a value -- DuckDB
    returns the whole row as a struct for `SELECT o FROM orders o`, measured. `count(*)` names
    nothing and reads nothing, so a star whose parent is COUNT does not count."""
    from sqlglot import exp

    if ast.find(exp.Columns) is not None:
        return True
    if any(not isinstance(star.parent, exp.Count) for star in ast.find_all(exp.Star)):
        return True
    relations = {name.lower() for t in ast.find_all(exp.Table)
                 for name in (t.name, t.alias_or_name) if name}
    return any(not column.table and column.name.lower() in relations
               for column in ast.find_all(exp.Column))


def _scoped_facts(tf: TableFacts, grants, columns: Sequence[Column],
                  relationships) -> TableFacts:
    """A table's facts with what this identity may not see taken out (M143).

    A canonical measure or the default time column is kept only where `expression_reads_raw`
    keeps a metric (Codex's review of #121 found the block naming `count(secret_code)` after the
    metric selector had withheld it). The grain and each gotcha are prose, kept only where the
    identity can see every dependency enrichment recorded for that text -- a column read raw, a
    table granted, and anything the snapshot does not hold seen by no one. A fact with none
    recorded is kept only for an identity that reads every column of the table raw and holds
    every related table: the owner's rule (2026-10-14) for facts enriched before dependencies
    were recorded, or reworded since.
    """
    measures = {name: expr for name, expr in tf.canonical_measures.items()
                if expression_reads_raw(expr, tf.object_id, columns, grants)}
    time = tf.default_time_column
    if time and not expression_reads_raw(time, tf.object_id, columns, grants):
        time = None

    # Every name here is matched to decide what is GRANTED, so it is folded no wider than the
    # engine: ASCII letters only (M154). Folding every letter let a grant on `Ä` show a fact that
    # depends on an ungranted `ä`. Narrower only makes a dependency name nothing, which is withheld.
    fold = ascii_lower
    granted = {fold(o) for o in grants.objects}
    by_key: dict[tuple[str, str], list[Column]] = {}
    tables: set[str] = set()
    for column in columns:
        by_key.setdefault((fold(column.object_id), fold(column.name)), []).append(column)
        tables.add(fold(column.object_id))

    def visible(dep: str) -> bool:
        # `table.column` or `table`; a dotted table makes the two readings ambiguous, so each
        # one that names something must be visible, and one naming nothing sees no one.
        table, _, name = fold(dep).rpartition(".")
        as_column = by_key.get((table, name)) if table else None
        as_table = fold(dep) in tables
        if not as_column and not as_table:
            return False
        if as_column and not (table in granted and all(read_raw(c, grants) for c in as_column)):
            return False
        return not as_table or fold(dep) in granted

    def unrestricted() -> bool:
        if relationships is None:
            return False
        own = fold(tf.object_id)
        related = {fold(r.to if fold(r.from_) == own else r.from_)
                   for r in relationships if own in (fold(r.from_), fold(r.to))}
        return (own in granted and related <= granted
                and all(read_raw(c, grants) for c in columns if fold(c.object_id) == own))

    def shown(text: str) -> bool:
        deps = tf.reads.get(text)
        return unrestricted() if deps is None else all(visible(d) for d in deps)

    grain = tf.grain if tf.grain and shown(tf.grain) else None
    gotchas = [g for g in tf.gotchas if shown(g)]
    return tf.model_copy(update={"canonical_measures": measures, "default_time_column": time,
                                 "grain": grain, "gotchas": gotchas})


_SAID: set[tuple[str, str]] = set()
_SAID_LOCK = threading.Lock()


def _say_index_is_another_version(indexed: str, served: str) -> None:
    """Once per (index, served) pair: tables are ranked on another version's index until `mnemiq build`, and in direct
    mode a restart, so a table that version has not seen is not retrieved."""
    with _SAID_LOCK:
        if (indexed, served) in _SAID:
            return
        _SAID.add((indexed, served))
    logger.warning("the card index was built for snapshot %s and the snapshot served is %s: tables are ranked on %s's "
                   "index, and a table it has not seen is not retrieved, until `mnemiq build` (and, without a control "
                   "database, a restart)", indexed, served, indexed)


# The most corrections a question is shown, as many as the past corrections measured beside it.
MAX_CORRECTIONS = 5


def _retrieve_examples(con, embedding, allowed: set[str], k: int = 5, *,
                       not_raw: frozenset[tuple[str, str]],
                       held: frozenset[tuple[str, str]] | None = None,
                       table: str = "example", at_least: float | None = None) -> list[Example]:
    """Top-k validated examples by QUESTION similarity to the asked question -- on-target
    few-shot, not per-table. Never surfaces an example touching a table outside the grants, nor
    one reading a column the identity does not read raw (`not_raw`, M144): its SQL would show the
    model that column's name and use, which the card withheld. With `held`, only the examples it
    names, as (question, SQL), are eligible: the served snapshot's, so one it withdrew is never
    shown from an index built for another (M392). `table` is where they are indexed (`semantic.store`), and with
    `at_least`, one whose question is less alike than that is left out."""
    if not allowed or held is not None and not held:
        return []  # no eligible table or example: an empty answer, not a query `IN ()` would fail
    placeholders = ", ".join("?" for _ in allowed)
    # Never built -- checked explicitly, by name, schema AND catalog (matching
    # DefinitionIndex.nearest's identical check; a same-named table in a different attached
    # catalog must not pass this, the mistake `declared_width` made before it was fixed to use
    # DESCRIBE), rather than inferred from catching duckdb.CatalogException around the query
    # below: a missing TABLE and a missing FUNCTION raise that same exception type, so catching
    # it there would also silently swallow a genuinely broken query. This is the common,
    # unremarkable state (examples were never built, or enrich_examples is off), so it is not
    # logged -- every one of retrieve()'s callers would otherwise warn on every call.
    table_exists = con.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = ? "
        "AND table_schema = current_schema() AND table_catalog = current_database()", [table]
    ).fetchone()
    if table_exists is None:
        return []
    try:
        # Ties broken on every selected column but the score: `example` has no key, and DuckDB returns tied rows in no fixed
        # order, so tied examples would otherwise change order, or which ones make the k * 3 cut, per call (M149).
        # Every table an example reads, not its own alone, is checked against `allowed` before the cut: checked only
        # after it, examples reading a table outside it could fill the cut and leave none that may be shown. Checked
        # again below, as stored, so the store's reading of `tables` can only leave an example out.
        # The held examples are matched in the query, before the cut, so a withdrawn one never takes a held one's
        # place: on the pair, as two parallel lists, the position of each in the other's.
        pairs = sorted(held) if held is not None else []
        # Of the corrections, which are few, every one: three times `k` nearer ones reading a column this identity does not
        # read raw would leave none that it does. The examples keep the cut their ranking was measured with.
        cut = k * 3 if at_least is None else max(k * 3, len(pairs))
        rows = con.execute(
            "SELECT question, sql, tables, object_id, "
            f"array_cosine_similarity(embedding, ?::FLOAT[{len(embedding)}]) AS s "
            f"FROM {table} WHERE object_id IN ({placeholders}) "
            "AND list_has_all(?::VARCHAR[], from_json(tables, '[\"VARCHAR\"]')) "
            + ("AND list_contains(?::STRUCT(q VARCHAR, s VARCHAR)[], {'q': question, 's': sql}) "
               if held is not None else "")
            + "ORDER BY s DESC, object_id, question, sql, tables LIMIT ?",
            [embedding, *allowed, sorted(allowed),
             *([[{"q": q, "s": sql} for q, sql in pairs]] if held is not None else []), cut],
        ).fetchall()
    except Exception as exc:
        # The table exists but the query still failed. The case this branch is FOR is an
        # embedding-width mismatch (duckdb.BinderException) -- example is sized and refused
        # independently of semantic_object (see refuse_if_mismatched), so retrieve()'s own guard
        # on semantic_object does not catch a mismatch confined to example alone -- but this also
        # catches an unavailable array function or similar, same as DefinitionIndex.nearest's
        # identical broad catch. Logged, unlike the missing-table case above: this is not the
        # ordinary "not built yet" state, and the build path would refuse the identical mismatch
        # loudly (semantic/store.py, `_example_rows`). Still returns [] rather than raising --
        # examples are a supplementary few-shot enhancement, never load-bearing for an answer, so
        # losing them is the correct degrade even though it is worth a line in the log.
        logger.warning("example retrieval failed; few-shot examples skipped: %s", exc)
        return []
    out: list[Example] = []
    for question, sql, tables_json, object_id, alike in rows:
        if at_least is not None and not alike >= at_least:  # nor one whose likeness is no number
            continue
        tables = json.loads(tables_json)
        # An example must not reveal a forbidden table, nor a column this identity may not read.
        if set(tables) <= allowed and _reads_only_raw(sql, not_raw):
            out.append(Example(question=question, sql=sql, tables=tables, object_id=object_id))
        if len(out) >= k:
            break
    return out


def examples_shown(snapshot, grants: GrantSet) -> list[Example]:
    """`snapshot`'s examples whose words this identity may be shown, in order. What their SQL reads is asked apart
    (`_reads_only_raw`), of every example.

    A question a person certified has its words by that person's choice, and is among them. One the model wrote can name
    anything on the card it was written from, its table's whole, and nothing records what it names. So it is among them
    only for an identity that reads all that went into that card: every column of its table and of each table its SQL
    reads, raw; and each table joined to it, either way, granted, with the join's columns read raw, since a card names
    them. That is the rule for a fact with no dependencies recorded (`_scoped_facts`), the join's columns added. What
    the card said is read from the snapshot, which holds it still: `enrich --add` keeps no question whose table's card
    has lost something (`with_questions_of_cards_kept`).

    A join can lead to a table the snapshot does not hold, another source's, and that one takes a grant from everybody.

    Where the rest cannot be told, only for an identity from whom nothing in the snapshot is withheld: a database comment on
    its table or a column of it can name anything there is (`build_cards`, `comments_shown`), a merged federated snapshot
    holds no joins (`known_relationships`), nor does one whose joins could not be read, and one that holds certified
    examples unmarked cannot say which are the model's (`feedback.lay.unmarked_certified`)."""
    if all(example.source for example in snapshot.examples):
        return list(snapshot.examples)
    from mnemiq.feedback.lay import unmarked_certified

    # Folded as `_scoped_facts` folds a name to match it, ASCII letters alone: a join or a table spelled in another case
    # is every table it could be, and each has to be readable.
    fold = ascii_lower
    tables: dict[str, set[str]] = {}
    for binding in snapshot.source_bindings:  # a table is one there is though its columns were not read
        tables.setdefault(fold(binding.object_id), set()).add(binding.object_id)
    hidden: set[tuple[str, str]] = set()
    held: set[tuple[str, str]] = set()
    for column in snapshot.columns:
        table = fold(column.object_id)
        tables.setdefault(table, set()).add(column.object_id)
        held.add((table, fold(column.name)))
        if not read_raw(column, grants):
            hidden.add((table, fold(column.name)))
    granted = {table for table, spelled in tables.items() if spelled <= set(grants.objects)}
    nothing_withheld = not hidden and granted == set(tables)
    relationships = known_relationships(snapshot)
    unread = any(job.id == "infer:relationships" and job.status == "failed" for job in snapshot.jobs)
    untold = relationships is None or unread or unmarked_certified(snapshot)

    whole = granted - {table for table, _name in hidden}
    commented = {fold(column.object_id) for column in snapshot.columns if column.comment}
    commented |= {fold(binding.object_id) for binding in snapshot.source_bindings if binding.comment}
    # The tables with a join, either way, to a table not granted or by a column not read raw. A join can lead `outside`, to
    # a table of another source that this snapshot holds no column of: that one has to be granted, by its name, to
    # somebody from whom nothing here is withheld too, and nobody else can be told to read the column it joins by.
    open_columns = held - hidden
    outside: set[str] = set()
    past_a_join: set[str] = set()
    for relationship in relationships or ():
        ends = [(fold(relationship.from_), relationship.from_, {fold(key.left) for key in relationship.join_keys}),
                (fold(relationship.to), relationship.to, {fold(key.right) for key in relationship.join_keys})]
        for (table, _, _), (other, named, keys) in (ends, ends[::-1]):
            if other not in tables:
                (past_a_join if named in grants.objects else outside).add(table)
            elif other not in granted or not all((other, key) in open_columns for key in keys):
                past_a_join.add(table)

    def readable(example: Example) -> bool:
        own = fold(example.object_id)
        return own not in outside and (nothing_withheld or (
            not untold and own not in commented and own not in past_a_join
            and {own, *(fold(table) for table in example.tables)} <= whole))

    return [example for example in snapshot.examples if example.source or readable(example)]


def examples_held(snapshot, grants: GrantSet, *, corrections: bool) -> frozenset[tuple[str, str]] | None:
    """`snapshot`'s corrections, or those of its other examples this identity may be shown (`examples_shown`), as the
    (question, SQL) an index is read by; None without one. Apart, though each has its own index: a correction since retired
    can be word for word an example still held, and the index of an earlier snapshot would then show it as one a person
    approves."""
    if snapshot is None:
        return None
    return frozenset((e.question, e.sql)
                     for e in (snapshot.corrections if corrections else examples_shown(snapshot, grants)))


def without_its_own_correction(snapshot, case_id: str | None, question: str):
    """`snapshot` as a question being graded is shown it: without the correction its own eval case came with (they share
    an id), or one of the same question, either of which holds the answer."""
    from mnemiq.feedback.corrections import same_question

    kept = [c for c in snapshot.corrections if c.correction_id != case_id and not same_question(c.question, question)]
    return snapshot if len(kept) == len(snapshot.corrections) else snapshot.model_copy(update={"corrections": kept})


@functools.lru_cache(maxsize=4096)
def _reads_only_raw(sql: str, not_raw: frozenset[tuple[str, str]]) -> bool:
    """Does an example's SQL read no column in `not_raw`? Asked of `check_cls`, the decider's own
    column resolution, so an alias, a CTE or an unqualified name resolves as it would on a real
    query. Enrichment stores an example as an approved plan in the deciding dialect -- `duckdb`
    for every source `adapters/resolve.py` builds but Oracle, which is `oracle`; an adapter kind
    added there with its own dialect would land here -- while feedback capture stores the
    SQL an operator wrote, in any spelling. One neither parser reads is withheld, since what it
    reads cannot be checked, and logged, since an operator would otherwise see only examples
    missing from the prompts of identities with something withheld.

    Kept by its arguments, which are all it reads: the opening screen asks it of every example until it has enough to
    offer, and parsing is what it costs."""
    if not not_raw:
        return True
    import sqlglot

    from mnemiq.sql.cls import check_cls
    from mnemiq.sql.policy import AccessPolicy

    from sqlglot import exp

    from mnemiq.semantic.expr_columns import keyword_columns

    withheld_tables = {obj.lower().rsplit(".", 1)[-1] for obj, _ in not_raw}
    tokens = keyword_columns(sql)
    for dialect in ("duckdb", "oracle"):
        try:
            ast = sqlglot.parse_one(sql, read=dialect)
        except Exception:  # noqa: BLE001 -- try the other dialect; neither means not shown
            continue
        # A read of columns no node names cannot be seen by `check_cls`, which checks named ones
        # (Codex's review of #121): `SELECT COLUMNS('secret_code') FROM orders` returns the column.
        # Withheld when any table the example reads has a withheld column.
        # The tables read: the parse's names, and every table the text names anywhere, by the
        # last part of a dotted token, since the parse names some wrongly or not at all:
        # `query_table('orders')` is a Table with no name to sqlglot and `query_table('main.orders')`
        # names the table inside a dotted string, `TABLE orders` is a Table named `TABLE` and a
        # CTE over it is its own name, and DuckDB reads orders through each (the review gate on
        # the second and third commits); a name quoted inside the string (`query_table('"orders"')`)
        # keeps its quotes as a token, stripped here (the gate on the third).
        read = {t.name.lower() for t in ast.find_all(exp.Table)} | {
            token.rsplit(".", 1)[-1].strip('"`') for token in tokens}
        if "" in read:
            # A source the parse cannot name at all, a table function: DuckDB's `query_table`
            # reads the table named inside the string with quote characters dropped anywhere in
            # it (`'"ord""ers"'` is orders), so no token matches, and any withheld table may be the
            # one read (the review gate on the fourth commit).
            read |= withheld_tables
        if _reads_unnamed_columns(ast) and read & withheld_tables:
            return False
        # A column list renames by position (`FROM orders AS q(id, unit)`, a derived table's or
        # a CTE's list the same), so a withheld column reaches the text under a name no token
        # matches: `date_trunc(unit, id)` read orders.secret_code on DuckDB and passed (Codex's
        # first review of #181). Withheld wherever a list stands over a withheld table read.
        if read & withheld_tables and any(alias.columns for alias in ast.find_all(exp.TableAlias)):
            return False
        # DuckDB reads a column by its position too, `#2`, `# 2` or `#/**/2`, which no token
        # names (the review gate on the sixth, seventh and eighth commits): a `#` has no place in an
        # example over a withheld table, a positional reference there or MySQL's comment opener
        # elsewhere, so the character alone withholds, a string literal holding it included. A
        # table's name or alias as a value, the whole row as a struct (`SELECT orders FROM
        # orders`), the unnamed-columns rule withholds already.
        if read & withheld_tables and "#" in sql:
            return False
        # Any token of the example's text the engine reads as a column where a table the example
        # reads has a withheld column so named (M210, Codex's twenty-third review of #172):
        # `date_trunc(secret_code, id)` reads the column on DuckDB while sqlglot makes a string of
        # the unit, so the parse saw `id` alone and the example naming and using the withheld
        # column reached the uncleared's prompt. The selectors' rule (`keyword_columns`), held
        # here to the tables the example reads.
        if any(obj.lower().rsplit(".", 1)[-1] in read and col.lower() in tokens for obj, col in not_raw):
            return False
        return check_cls(ast, AccessPolicy(denied=set(not_raw)), dialect) is None
    logger.info("an example was withheld from an identity with columns withheld: its SQL parses as "
                "neither duckdb nor oracle, so the columns it reads cannot be checked: %.80s", sql)
    return False


_CONCEPT_CAP = 15  # total across all columns: a prompt block, not a data dump


def _resolve_concepts(question, columns, shown: set[str], index, grants) -> list[ResolvedConcept]:
    """Candidate codes for the question, for scheme-bound columns on RETRIEVED tables only, that
    the identity reads raw.

    TABLE safety is inherited: `shown` comes from cards already scoped to the identity's grants.
    COLUMN safety is not, and the docstring that said it was covered only tables (M144): a denied
    or masked column on a shown table had its code vocabulary resolved into the prompt.
    """
    out: list[ResolvedConcept] = []
    for column in columns:
        if column.object_id not in shown or column.code_scheme is None:
            continue
        if not read_raw(column, grants):
            continue
        for notation, label in index.nearest(column.code_scheme.id, question):
            out.append(ResolvedConcept(column.id, column.code_scheme.label, notation, label))
            if len(out) >= _CONCEPT_CAP:
                return out
    return out


@on_a_store_cursor
def retrieve(
    con: duckdb.DuckDBPyConnection,
    question: str,
    identity: IdentityContext,
    authz: AuthzProvider,
    embedder: Embedder,
    k: int = 5,
    definitions: Sequence[Definition] = (),
    metrics: Sequence[Metric] = (),
    dimensions: Sequence[Dimension] = (),
    table_facts: Sequence[TableFacts] = (),
    columns: Sequence[Column] = (),
    ontology_index=None,
    snapshot=None,
    card_style: str = "cards",
    grants: GrantSet | None = None,
    dialect: str | None = None,
    corrections_min_similarity: float | None = None,
    *,
    withheld: Callable[[str], bool] | None,
) -> ContextPacket:
    """Hybrid retrieval, scoped to the identity's grants *before* anything is ranked.

    An object the identity may not access is never scored, never ranked, never counted and
    never returned: the model cannot be tempted by a table it was never shown, and no packet
    can disclose that the table exists. Metadata is itself confidential -- a table named
    `layoff_plans` discloses by its mere existence.

    **That was true of tables and false of columns until M4.** The stored card is rendered once at
    enrich time from the whole snapshot, so a granted table's card carried every column, its
    pii_level and its harvested coded values. Given `snapshot`, the cards are re-rendered against
    the identity's column policy before they go in the packet. Ranking still runs on the stored,
    identity-independent card -- an index per grant set is combinatorial, and ranking is not a
    channel: nothing about a hidden column reaches the caller.

    `grants`, when given, are the identity's grants as the caller already resolved them for this
    question, and `authz` is not asked again (M13): a provider that re-reads its policy file per
    call could otherwise scope these cards against one version of it and the agent's decision
    against another.

    `withheld`, in direct mode, says which tables the request is shown nothing enrichment read from
    (`semantic.withheld.withheld_from`, worked out from the request's whole snapshot): no example reading one is
    retrieved, and they are left out before the examples are cut to `k`, so none takes the place of one that may be shown.
    The packet carries it on (`ContextPacket.withheld`), for the metric step's offer of values. Required: a caller says
    None itself, where no request's grants apply or, in Superset mode, where its own rule withholds instead.

    `corrections_min_similarity`, the setting of that name, is how alike a correction's question must be to be shown; None
    shows none.

    Every read of the store here runs on one store cursor of its own (`on_a_store_cursor`): requests retrieve from
    worker threads that share the store's connection.
    """
    if grants is None:
        grants = authz.grants_for(identity)
    packet = ContextPacket(
        question=question,
        cards=[],
        grant_fingerprint=grants.fingerprint,
        # The served snapshot's version from the start, so a packet the returns below leave without a card carries it
        # too (M392); without a snapshot, the index's, set where the cards are read.
        enrichment_version=snapshot.version if snapshot is not None else None,
        withheld=withheld,
    )
    if not grants.objects:
        return packet  # nothing is visible: do not even touch the index


    allowed = list(grants.objects)
    placeholders = ", ".join("?" for _ in allowed)

    # Both rankings break ties by object_id. DuckDB returns tied rows in no fixed order, and `_rank` numbers rows by
    # position, so without it the same question could reach the generator with its cards in another order (M149).
    # BM25 sorts on its score rounded to 9 places (M278): DuckDB sums a card's term scores in parallel, so cards that
    # differ only in their name (a family of same-shaped tables) score a last bit apart per execution, and the
    # sort key can be evaluated apart from the returned score. Unrounded, those near-ties never reach the tie-break and
    # which members make the cut changes per call. The cosine query below computes each row alone and needs no rounding.
    lexical = con.execute(
        f"""
        SELECT object_id, score FROM (
          SELECT object_id,
                 fts_main_semantic_object.match_bm25(object_id, ?) AS score
          FROM semantic_object
          WHERE object_id IN ({placeholders})
        ) WHERE score IS NOT NULL
        ORDER BY round(score, 9) DESC, object_id LIMIT ?
        """,
        [question, *allowed, k],
    ).fetchall()

    (embedding,) = embedder.embed([question])
    # The read-side twin of the check every rebuild runs before it writes anything
    # (semantic/store.py's builds, federated or not, and definition_index): an unguarded
    # array_cosine_similarity below raises DuckDB's own
    # duckdb.BinderException ("Array arguments must be of the same size") for the identical
    # width mismatch, with none of the write path's named remedy -- an operator who never rebuilt
    # would see only the crash, never told this store must be rebuilt for the embedder now
    # configured. Reuses refuse_if_mismatched rather than a second copy of the wording.
    refuse_if_mismatched(con, "semantic_object", len(embedding))
    semantic = con.execute(
        f"""
        SELECT object_id, array_cosine_similarity(embedding, ?::FLOAT[{len(embedding)}]) AS score
        FROM semantic_object
        WHERE object_id IN ({placeholders})
        ORDER BY score DESC, object_id LIMIT ?
        """,
        [embedding, *allowed, k],
    ).fetchall()

    lexical_rank, semantic_rank = _rank(lexical), _rank(semantic)
    fused: dict[str, float] = {}
    for object_id in {*lexical_rank, *semantic_rank}:
        score = 0.0
        if object_id in lexical_rank:
            score += 1.0 / (_RRF_K + lexical_rank[object_id])
        if object_id in semantic_rank:
            score += 1.0 / (_RRF_K + semantic_rank[object_id])
        fused[object_id] = score

    top = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    if not top:
        return packet

    rows = con.execute(
        "SELECT object_id, card, version FROM semantic_object WHERE object_id IN "
        f"({', '.join('?' for _ in top)})",
        [object_id for object_id, _ in top],
    ).fetchall()
    cards = {object_id: (card, version) for object_id, card, version in rows}

    scoped: dict[str, str] = {}
    if snapshot is not None:
        from mnemiq.semantic.cards import build_cards
        from mnemiq.sql.policy import build_access_policy

        # `card_style` reaches only THIS re-render, the identity-scoped copy handed to the
        # generator. `build_index` keeps the default, so the embedded card stays the form
        # top-k was measured on and retrieval is untouched by the generator's preference.
        scoped = {
            card.object_id: card.text
            for card in build_cards(
                snapshot, policy=build_access_policy(snapshot, grants), style=card_style,
                dialect=dialect)
        }
    # With a snapshot, only the scoped re-render is ever served (M274). The stored card is enrich time's whole-snapshot
    # text, denied columns and their values included, and the index can hold a table the current snapshot no longer does
    # (between a re-enrich that drops or renames it and the next build): that card is left out, never served stored.
    # Without a snapshot (scripts and eval that pass none) the stored card is what there is.
    packet.cards = [
        RetrievedCard(
            object_id=object_id,
            card=scoped[object_id] if snapshot is not None else cards[object_id][0],
            score=score,
        )
        for object_id, score in top
        if object_id in cards and (snapshot is None or object_id in scoped)
    ]
    # The served snapshot's version, never the index's: the index can be another snapshot's, between `enrich` and
    # `build`, and in direct mode until a restart, and the version keys the result cache and the trace (M392).
    indexed = next(iter(cards.values()))[1] if cards else None
    if snapshot is not None:
        packet.enrichment_version = snapshot.version
        if indexed is not None and indexed != snapshot.version:
            _say_index_is_another_version(indexed, snapshot.version)
    else:
        packet.enrichment_version = indexed
    _attach_facts(packet.cards, table_facts, card_style, grants=grants, columns=columns,
                  relationships=known_relationships(snapshot))
    # After the cards are chosen, because a certified measure rides with its table -- see
    # `semantic.measures` for why that rule differs from the glossary's word-matching one.
    table_ids = [c.object_id for c in packet.cards]
    # After the cards, not before: a bound definition rides with its table, so which tables were
    # retrieved has to be known first. It used to be selected before anything was ranked.
    packet.definitions = select_definitions(question, definitions, grants, table_ids)
    packet.metrics = select_metrics(table_ids, metrics, grants, columns=columns)
    packet.certified_metrics = certified_metric_ids(snapshot) if snapshot is not None else frozenset()
    packet.certified_dimensions = certified_dimension_ids(snapshot) if snapshot is not None else frozenset()
    packet.dimensions = select_dimensions(table_ids, dimensions, grants, columns=columns)
    # The served snapshot's columns where there is one, as its examples are its own: `columns` left out by a caller would
    # read as no column hidden.
    not_raw = frozenset((c.object_id, c.name) for c in (columns if snapshot is None else snapshot.columns)
                        if not read_raw(c, grants))
    # With a snapshot, an example qualifies only on granted tables the snapshot holds (M274): an example on a table it no
    # longer holds would pass the column check, which has no columns of that table to deny, and show its SQL. Every
    # table the example reads is checked against this set, its own included.
    eligible = set(grants.objects) & set(scoped) if snapshot is not None else set(grants.objects)
    if withheld is not None:
        eligible = {table for table in eligible if not withheld(table)}
    packet.examples = _retrieve_examples(con, embedding, eligible, k=k, not_raw=not_raw,
                                         held=examples_held(snapshot, grants, corrections=False))
    if corrections_min_similarity is not None:
        packet.corrections = _retrieve_examples(con, embedding, eligible, k=MAX_CORRECTIONS, not_raw=not_raw,
                                                held=examples_held(snapshot, grants, corrections=True), table="correction",
                                                at_least=corrections_min_similarity)
    if ontology_index is not None and packet.cards:
        packet.concepts = _resolve_concepts(
            question, columns, {c.object_id for c in packet.cards}, ontology_index, grants
        )
    return packet

from __future__ import annotations

import logging
import numbers
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from types import MappingProxyType

from sqlglot import exp
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, build_scope, traverse_scope

from mnemiq.contract import Column, Snapshot
from mnemiq.sql.identifiers import resolve_identifier
from mnemiq.sql.qualify import names_one_object, object_key
from mnemiq.sql.verdict import Refusal, RefusalCode

logger = logging.getLogger(__name__)

class KeyFacts(dict):
    """(object_id, column name) -> True when the column's non-null values are all distinct, False
    when some repeat. A column the profile never measured is ABSENT, and absence is never read as
    either.

    `partitions` maps (object_id, column, partition label) to the columns unique among that
    partition's rows (`Column.unique_within`). `counts` maps (object_id, column) to its exact
    (distinct, null) counts, for a column the profile counted exactly: what a derived table's grain
    is proved from (`_derived_grain`). A plain dict works wherever a KeyFacts does: it simply has
    no partitions and no counts.
    """

    partitions: MappingProxyType = MappingProxyType({})  # read-only default; key_facts sets its own
    counts: MappingProxyType = MappingProxyType({})  # likewise


PARTITIONS_JOB = "profile:partitions"  # recorded by enrich_structural once partitions are profiled
_warned: set[tuple[str, str]] = set()


def partitions_profiled(snapshot) -> bool:
    """Whether enrichment profiled key uniqueness per partition for this snapshot -- found or
    not. A database can legitimately record none, so the job, not the facts, is the signal.

    Coverage, not existence, as `inventory_for` learned for view discovery: a federated snapshot
    carries every source's jobs, re-keyed to its catalog, and one re-enriched source must not
    vouch for a legacy one. Every catalog in `registry` needs the job; a single source, one.
    `partial` counts: a failed partition query leaves only its own column without facts. So does
    `estimated`, a source profiled from its statistics, which has no partition facts at all: there the
    guard reads declared keys and estimates (`key_facts`), and a current-row join on a type-2
    dimension is refused, visibly, rather than a sum through a repeating key answered unguarded.
    """
    done = {j.source_id for j in getattr(snapshot, "jobs", None) or []
            if j.id == PARTITIONS_JOB and j.status in ("done", "partial", "estimated")}
    registry = getattr(snapshot, "registry", {}) or {}
    return set(registry) <= done if registry else bool(done)


def guard_on(setting: bool | None, snapshot) -> bool:
    """Whether the fan-out check runs for this snapshot. An explicit setting wins. Unset (auto),
    it runs exactly when the snapshot's partitions were profiled: on an older snapshot a
    current-row SCD join would be refused -- the join is correct, the key facts cannot yet show
    it -- so auto leaves that snapshot as it was, and says so once."""
    if setting is not None:
        return setting
    if partitions_profiled(snapshot):
        return True
    seen = (getattr(snapshot, "source_id", ""), getattr(snapshot, "version", ""))
    if seen not in _warned:
        _warned.add(seen)
        logger.warning(
            "fan-out guard off for snapshot %s of %r: it (or a federated source of it) was "
            "enriched before per-partition profiling, so current-row SCD joins would be refused. "
            "Re-enrich to turn it on, or set MNEMIQ_GUARD_FANOUT=1 to force it.", seen[1], seen[0])
    return False


def partition_label(value) -> str:
    """How a value names a profiled partition -- the one spelling profiling and the check share.

    `=true`, `=1`, `='Y'`, or `IS NULL`. A number is written as an integer when it is one, so a
    driver's 1.0 and a query's 1 meet; a string keeps its case, as SQL equality does.
    """
    if value is None:
        return "IS NULL"
    if isinstance(value, bool):
        return "=true" if value else "=false"
    if isinstance(value, numbers.Number):
        return f"={_exact(value)}"
    return f"='{value}'"


def _exact(value) -> str:
    """A number's exact decimal spelling: 1.0 and 1 meet, 1.50 and 1.5 meet, and every digit of an
    integer is kept. A float round trip spelled 2**53 and 2**53 + 1 the same, and profiling then
    gave one partition the other's facts.

    Built from the digits and exponent, never through `int()` or a context-bound `normalize()`: a
    query's literal is untrusted, and `1e5000` would exceed the integer-string limit while
    `1e99999999` would build a hundred-million-digit integer. Plain notation up to 30 places either
    side of the point, `str()` beyond. Two values never share a spelling: either form parses back to
    exactly the value it came from."""
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))  # a float's shortest repr
    except InvalidOperation:
        return str(value)
    if not number.is_finite():
        return str(number)
    sign, digits, exponent = number.as_tuple()
    kept = len(digits)
    while kept > 1 and digits[kept - 1] == 0:  # 1.50 -> 1.5, 10 -> 1E+1
        kept -= 1
    exponent += len(digits) - kept
    if digits[:kept] == (0,):
        return "0"  # -0 is 0 to SQL
    canonical = Decimal((sign, digits[:kept], exponent))
    return format(canonical, "f") if -30 <= exponent <= 30 else str(canonical)


# A column profiled from the source's statistics repeats when its estimated distinct count is at most this share of
# its estimated non-null rows. An approximate distinct count (a few percent off) can never prove a key, but it can
# show a column repeats: 400 values over 1,000 rows is not a key however rough the 400. Nearer the rows it says
# nothing, and unknown never fires the guard.
REPEATS_AT_MOST = 0.5


def key_facts(snapshot: Snapshot) -> KeyFacts:
    """Which columns hold each value at most once, from the profile enrichment already took.

    Declared foreign keys are not enough and are not used: `fact_claim` and `fact_premium` share
    `policy_id` with no relationship declared between them, which is exactly how a chasm trap
    escapes schema metadata. The profile's `count(DISTINCT col)` is exact, so this is a fact about
    the data at profiling time, not an estimate.

    A column profiled from the source's statistics has no exact counts. It is unique only where the
    source declares and enforces a single-column key on it (`declared_unique`), and repeats only
    where its estimate is far below its rows (`REPEATS_AT_MOST`); otherwise it is unknown. Exact
    counts, where a column has them, decide.
    """
    facts = KeyFacts()
    partitions: dict[tuple[str, str, str], frozenset[str]] = {}
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    for column in snapshot.columns:
        for label, unique in (column.unique_within or {}).items():
            partitions[(column.object_id, column.name, label)] = frozenset(unique)
        if column.row_count is not None and column.distinct_count is not None and column.null_count is not None:
            facts[(column.object_id, column.name)] = (
                column.distinct_count == column.row_count - column.null_count
            )
            counts[(column.object_id, column.name)] = (column.distinct_count, column.null_count)
        elif column.declared_unique:
            facts[(column.object_id, column.name)] = True
        elif _repeats_by_estimate(column):
            facts[(column.object_id, column.name)] = False
    facts.partitions = partitions
    facts.counts = MappingProxyType(counts)
    return facts


def _repeats_by_estimate(column: Column) -> bool:
    estimate = column.estimate
    if estimate is None or estimate.rows is None or estimate.distinct is None or estimate.nulls is None:
        return False
    non_null = estimate.rows - estimate.nulls
    return non_null > 0 and estimate.distinct <= REPEATS_AT_MOST * non_null


def _unique(facts: KeyFacts, table: str, columns: tuple[str, ...]) -> bool | None:
    """Whether `columns` together hold each value once in `table`: True, False, or None (unknown).

    The profile measures one column at a time. Any member that is unique makes the whole key
    unique; a single repeating column is a definite False. Several columns that each repeat may
    still be unique TOGETHER, which a per-column profile cannot tell -- unknown, and unknown
    never fires.
    """
    known = [facts.get((table, c)) for c in columns]
    if any(k is True for k in known):
        return True
    if len(columns) == 1 and known[0] is False:
        return False
    return None


def _spelling(name: str, names) -> str | None:
    """The snapshot's spelling of a column the SQL named, ignoring case, or None.

    Case only -- the rule `names_one_object` applies to tables, with the same open question
    (M55: a quoted identifier is case-sensitive in Postgres, and quoting is gone by now).
    """
    hits = [n for n in names if n.lower() == name.lower()]
    return hits[0] if len(hits) == 1 else None


def value_terms(e: exp.Expression | None) -> list[list[exp.Column]]:
    """An aggregate's argument split into additive terms, each as its value columns.

    A term is inflated when it reads a repeated table and no table that appears once per join row.
    Such a table gives the term its grain: join rows map one-to-one onto its rows, so a term
    computed per row sums each of them once. `SUM(li.quantity * p.unit_price)` is right though `p`
    repeats per line item, and reading it as two columns refused the canonical revenue query.
    Columns share a term only through a product or a quotient; any other function passes its
    arguments' terms through, so `ROUND(li.quantity + p.unit_price, 2)` still sums `p.unit_price`
    on its own. Splitting only at the operators it knows would approve every wrapper it does not.
    """
    return [term for term in _terms(e) if term]


# Multiplying out is exponential in nesting depth. Past this, a product falls back to one term per
# column, plus the constant term if both sides had one: coarser, and it refuses whatever the full
# expansion would -- every expanded term that fires contains a column that fires alone.
_MAX_TERMS = 64

Terms = list[list[exp.Column]]


def _product(left: Terms, right: Terms) -> Terms:
    if len(left) * len(right) <= _MAX_TERMS:
        return [a + b for a in left for b in right]
    # Dropping the constant term let an enclosing `* p.unit_price` merge back into `li`'s terms:
    # seven `(li.quantity + 1)` factors approved what one refused.
    columns = dict.fromkeys(c for term in left + right for c in term)
    return [[c] for c in columns] + ([[]] if [] in left and [] in right else [])


def _literal(e: exp.Literal) -> Terms:
    # Zero is no term at all; any other constant is the EMPTY term.
    return [] if e.is_number and not str(e.this).strip("0.") else [[]]


def _choice(e: exp.Expression, walk) -> Terms | None:
    # A choice -- IF, CASE, COALESCE, NULLIF -- is one of its value branches per row, each read by
    # `walk`; its conditions, a simple CASE's operand and NULLIF's comparand are never values.
    # `SUM(CASE WHEN p.region = 'east' THEN c.amount ELSE 0 END)` sums `c`; repeating `p` rows does
    # not corrupt it. The prototype that counted every column inside the aggregate fired on 14.6%
    # of BIRD's own gold for this shape. None when `e` is not a choice.
    if isinstance(e, exp.If):
        return walk(e.args.get("true")) + walk(e.args.get("false"))
    if isinstance(e, exp.Case):
        out: Terms = []
        for branch in e.args.get("ifs") or []:
            out += walk(branch.args.get("true"))
        return out + walk(e.args.get("default"))
    if isinstance(e, exp.Coalesce):
        out = walk(e.this)
        for arg in e.expressions:
            out += walk(arg)
        return out
    if isinstance(e, exp.Nullif):  # its first argument, or NULL
        return walk(e.this)
    return None


def _terms(e: exp.Expression | None) -> Terms:
    # A non-zero constant is the EMPTY term: dropped at the top, but under a product it leaves the
    # other factor alone -- `(li.quantity + 1) * p.unit_price` sums `p.unit_price` per line item.
    # Zero and NULL are no term at all, so `IIF(x, li.quantity, 0) * p.unit_price` is one term.
    if e is None or isinstance(e, exp.Null):
        return []
    if isinstance(e, exp.Literal):
        return _literal(e)
    if isinstance(e, exp.Column):
        return [[e]]
    if isinstance(e, (exp.Add, exp.Sub)):
        return _terms(e.left) + _terms(e.right)
    if isinstance(e, exp.Mul):
        return _product(_terms(e.left), _terms(e.right))
    if isinstance(e, exp.Div):
        # Each side once: recomputing the denominator per numerator term cost width ** depth.
        return _product(_terms(e.left), _alternatives(e.right))
    if (branches := _choice(e, _terms)) is not None:
        return branches
    # Any other node: its arguments' terms, side by side. An argument with no column in it -- a
    # precision, a CAST's type -- is a parameter, not a summand.
    out = []
    for child in e.iter_expressions():
        terms = _terms(child)
        if any(terms):
            out += terms
    return out or [[]]


def _alternatives(e: exp.Expression | None) -> Terms:
    # The values a denominator can take, each as the columns it reads. A choice is one alternative
    # per branch, as in a product: dividing by `COALESCE(li.quantity, 1)` divides by 1 on some
    # rows, and there the numerator is summed alone. Flattened into one factor, the denominator
    # approved `p.unit_price / COALESCE(li.quantity, 1)` while the product was refused. A sum is
    # NOT split -- 1 / (a + b) is not 1/a + 1/b -- so anything else is one factor per combination
    # of its arguments' alternatives.
    if e is None or isinstance(e, exp.Null):
        return []
    if isinstance(e, exp.Literal):
        return _literal(e)
    if isinstance(e, exp.Column):
        return [[e]]
    if (branches := _choice(e, _alternatives)) is not None:
        return branches
    out: Terms = [[]]
    for child in e.iter_expressions():
        alternatives = _alternatives(child)
        if any(alternatives):
            out = _product(out, alternatives)
    return out


def check_fanout(
    ast: exp.Expression,
    visible: dict[str, set[str]],
    facts: KeyFacts,
    dialect: str | None = None,
    target: str | None = None,
) -> Refusal | None:
    """Refuse an aggregate whose rows a join has multiplied (register M109).

    `FROM fact_claim JOIN fact_premium ON policy_id` with a SUM on each side repeats every claim
    once per premium row on its policy; the query runs, and the total is silently inflated. Per
    SELECT scope, over its base tables and the aggregating derived tables it reads by a key:

    1. collect equi-joins (JOIN ... ON, USING, WHERE a.x = b.y);
    2. ask `facts` whether each side's key is unique;
    3. a table is DUPLICATED when a walk outward from it enters another table by a key that
       repeats there;
    4. refuse SUM/AVG over a term (`value_terms`) that reads a duplicated table and no table
       shown to appear once per row, or a count-like aggregate (COUNT(x), COUNT(*), a SUM of
       constants) only when EVERY table is duplicated -- a count over a plain one-to-many counts
       the finer table, which may be what was asked.

    Never fires on MIN, MAX, or any DISTINCT aggregate (immune to repetition), or on a join whose
    key uniqueness is unknown. A CTE or subquery that aggregates or de-duplicates, keyed to exactly
    one other table and that one a base table (a leaf of the join), is a source of the walk with its own grain (`_derived_grain`, M539):
    unique on its whole grouping key, so the pre-aggregated rewrite this asks for passes; repeating
    on part of it where the profile proves so; unknown otherwise (a limit or a window, say, leaves
    it unknown, not unread, so its own columns still count). One the grain reader does not read (a
    sample, a lateral, a star) is opaque, as before. One that only passes a join's rows through is,
    where sqlglot can merge it, merged into its parent and checked flat (`_merged`).
    """
    # The engine that runs it (`target`, else the dialect it is written in) decides what a subquery may read.
    laterals = _laterals(ast, visible, target or dialect) if ast.find(exp.Subquery) else frozenset()
    found = _check_scopes(ast, visible, facts, lambda body: laterals is None or id(body) in laterals)
    if found is None and (ast.find(exp.Subquery) or ast.find(exp.CTE)):
        # The merged SQL is a copy, whose nodes no `id` names: each lateral's SELECT carries a mark into it instead.
        marked = [(body, body.meta.get(_LATERAL_META, _ABSENT)) for body in ast.find_all(exp.Select)
                  if laterals and id(body) in laterals]
        for body, _ in marked:
            body.meta[_LATERAL_META] = _LateralMark()
        try:
            merged = _merged(ast, visible, dialect)
        finally:
            for body, prior in marked:  # the caller's tree as it came
                if prior is _ABSENT:
                    body.meta.pop(_LATERAL_META, None)
                else:
                    body.meta[_LATERAL_META] = prior
        if merged is not None:
            found = _check_scopes(merged, visible, facts, lambda body: laterals is None or isinstance(
                body.meta.get(_LATERAL_META), _LateralMark))
    return found


@dataclass(frozen=True)
class OffGrain:
    """Why a join leaves a table off its own grain. `repeats` where that is a fact about the join, read from its keys:
    a key the table meets is known not unique. Not where mnemiq cannot tell: a key with no uniqueness profile or not
    known to be unique, a key a range narrows, a source it cannot read, a table joined by no key to every other table
    (whose rows a range or an expression join may still meet once each)."""

    reason: str
    repeats: bool


def tables_off_their_grain(
    ast: exp.Expression,
    visible: dict[str, set[str]],
    facts: KeyFacts,
    dialect: str | None = None,
) -> dict[str, OffGrain]:
    """Each table of a join that the join does not leave at its own grain, with why (`OffGrain`).

    A table is at its own grain when each of its rows appears at most once in the join: every walk
    outward from it enters each other table by a key known unique there, and it is keyed to every
    other table. Any aggregate over its columns -- a count or a SUM of constants as much as a SUM
    or AVG -- then reads each of its rows at most once. `check_fanout` excuses a count over a
    repeated table unless every table repeats, since it may be a count of the finer table, which
    may be what was asked; a measure defined on one table's own rows has no such reading, so this
    reports every such table, on the same facts and the same walk:

    - a repeated table: `each T row is repeated once per matching W row (W.k is not unique)`, the
      words `check_fanout` refuses with;
    - a table that meets another by a key not known unique there, so that nothing says how often
      its rows meet that table's: `mnemiq cannot tell whether this join repeats T's rows: W.k has
      no uniqueness profile` (a key of several columns `is not known to be unique`; where a range of
      W's own columns narrows the join on a key that repeats, mnemiq cannot read whether the range
      leaves one row per key). A key is known unique where the profile says so, or a profiled
      partition a filter picks pins it;
    - a table joined by no key to every other table (a CROSS JOIN, a comma, a range or an
      expression join): `T is joined by no key to every other table`, since nothing the profile
      holds says how often its rows meet the others'.

    A key pair is read only from an equality that is a top-level conjunct of an ON or WHERE: an
    equality under OR, NOT, CASE or COALESCE is no key. An outer join's ON (LEFT, RIGHT or FULL)
    keys only the table it brings in to the tables before it, never two of those to each other;
    and a table a LEFT or FULL JOIN brings in joins no two tables before it either: a walk reaching
    it from one of them stops there toward the others, since the join keeps every row of their
    product, matched or not. The join is the outermost SELECT's FROM tree, a pass-through derived
    table merged into it where sqlglot can (`_merged`, which reads `dialect`). Keyed by the
    table's object id in `visible`.

    Being the stricter reading, it fails closed: where the FROM tree holds a source the walk does
    not read -- a derived table it cannot merge, a table `visible` names twice or not at all, two
    aliases that fold to one -- every table in the tree is off its grain, a derived table's and a
    parenthesized join's included: `mnemiq cannot read how this join meets T's rows`, keyed by its
    object id or, unresolved, its name as `dialect` reads it (folded unless quoted).
    """
    if ast.find(exp.Subquery) or ast.find(exp.CTE):
        merged = _merged(ast, visible, dialect)
        if merged is not None:
            ast = merged
    scope = build_scope(ast)
    if scope is None or not isinstance(scope.expression, exp.Select):
        raise ValueError("tables_off_their_grain reads the join of one SELECT")
    sources = _sources(scope, visible)
    frm = scope.expression.args.get("from_")
    nodes = ([frm.this] if frm else []) + [j.this for j in scope.expression.args.get("joins") or []]
    if not _reads_every_source(nodes, sources, visible):
        unread: dict[str, OffGrain] = {}
        for node in nodes:
            for found in node.find_all(exp.Table):  # in a derived table or a parenthesized join too
                # Unresolved, as the engine reads its name: the name the planner gives a joined table.
                table = (_visible_table(found, visible) or resolve_identifier(found.this, dialect)
                         or object_key(found))
                unread[table] = OffGrain(f"mnemiq cannot read how this join meets {table}'s rows", repeats=False)
        return unread
    if len(sources) < 2:
        return {}
    walk = _walk(scope.expression, sources, visible, facts, conjunct_keys=True)
    off: dict[str, OffGrain] = {}
    for alias, table in walk.sources.items():
        if alias in walk.dup:
            entered, key = walk.dup[alias]
            off[table] = OffGrain(_repeated(table, walk.sources[entered], key), repeats=True)
        elif alias in walk.unsure:
            entered, key, profiled = walk.unsure[alias]
            other = walk.sources[entered]
            named = f"{other}.{', '.join(key)}"
            if len(key) > 1:  # each column may be profiled; the profile cannot say whether they are unique together
                why = f"{named} is not known to be unique"
            elif profiled is None:
                why = f"{named} has no uniqueness profile"
            else:
                why = (f"{named} is not unique, and mnemiq cannot read whether the join's range on {other} leaves "
                       "one row per key")
            off[table] = OffGrain(f"mnemiq cannot tell whether this join repeats {table}'s rows: {why}",
                                  repeats=False)
        elif alias not in walk.keyed:
            off[table] = OffGrain(f"{table} is joined by no key to every other table", repeats=False)
    return off


def _merged(ast: exp.Expression, visible: dict[str, set[str]],
            dialect: str | None = None) -> exp.Expression | None:
    """The query with its pass-through derived tables merged into their parents, where sqlglot can.

    Opaque derived sources were a bypass: `SELECT SUM(t.x) FROM (SELECT c.x FROM claim c JOIN
    premium p ON ...) t` got an inflated sum approved, and BIRD gold that computes its inflation
    that way hid from the gold check. sqlglot's `merge_subqueries` merges a derived table only when
    the result means the same -- never one that aggregates or de-duplicates -- so a merged query is
    checked like any flat one. This NARROWS the bypass rather than closing it: sqlglot also leaves
    a CTE read more than once, and some derived tables under an outer join, unmerged, and those
    stay opaque (the CTE case is pinned in the tests). Anything qualify or merge cannot handle
    leaves the check as it was.
    """
    schema: dict = {}
    for object_id, columns in visible.items():
        node = schema
        *parents, name = object_id.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[name] = {c: "TEXT" for c in columns}
    # A catalog that mixes bare and qualified object ids is a schema sqlglot rejects (it wants one
    # nesting depth), which silently switched the merge off for every query against it. Without
    # a schema, qualify still resolves every column the query itself qualifies.
    for attempt in (schema, None):
        try:
            return merge_subqueries(qualify(ast.copy(), schema=attempt, dialect=dialect,
                                            quote_identifiers=False,
                                            validate_qualify_columns=False))
        except Exception as exc:  # noqa: BLE001 -- unmergeable is not evidence of fan-out
            if attempt is None:
                logger.warning("fan-out check could not merge derived tables: %s", exc)
    return None


def _check_scopes(ast: exp.Expression, visible: dict[str, set[str]], facts: KeyFacts,
                  lateral: Callable[[exp.Expression], bool] = lambda body: False) -> Refusal | None:
    try:
        scopes = traverse_scope(ast)
    except Exception as exc:  # noqa: BLE001 -- an unresolvable scope is not evidence of fan-out
        logger.warning("fan-out check skipped, scope did not resolve: %s", exc)
        return None
    for scope in scopes:
        select = scope.expression
        if not isinstance(select, exp.Select):
            continue
        sources, seen, derived = _scope_sources(scope, visible, facts, lateral)
        if len(sources) < 2:
            continue
        found = _check_scope(select, sources, seen, facts, derived)
        if found is not None:
            return found
    return None


# The prefix of a derived table's object id in a walk: no snapshot object id starts with NUL, so none can collide.
_DERIVED = "\x00derived:"


# Engines that run a subquery in FROM once per row of the items before it without LATERAL (an implicit lateral); the
# others reject a reference to them, so no derived subquery a query runs there reads the joining row. None: unknown,
# read as one that does.
_IMPLICIT_LATERAL_DIALECTS = frozenset({None, "duckdb"})


class _LateralMark:
    """What `check_fanout` sets in a lateral subquery's SELECT's `meta` (under `_LATERAL_META`) for the pass over the
    merged SQL, whose copy carries it. A private type: SQL text sets `meta` only to strings (`/* sqlglot.meta k=v */`),
    so no query can mark a subquery and so have it left unread."""


_LATERAL_META = "mnemiq_fanout_lateral"
_ABSENT = object()


def _laterals(ast: exp.Expression, visible: dict[str, set[str]], dialect: str | None) -> frozenset[int] | None:
    """The SELECTs (by `id`) of the derived subqueries in `ast` that may read the row of the scope joining them
    (`_reads_outer`), read on the query as written: the merging `_merged` does can move a bare name beside a table that
    has it and so rebind it (`WITH x AS (... WHERE f.id = cid)` merged into a SELECT beside g, whose cid the engine
    never reads there). Empty on an engine with no implicit lateral; None where the query's scopes do not resolve or
    the check itself raises, and no derived subquery is read then."""
    if (str(dialect).lower() if dialect else None) not in _IMPLICIT_LATERAL_DIALECTS:
        return frozenset()
    found: set[int] = set()
    try:
        for scope in traverse_scope(ast):
            for _, (_, source) in scope.selected_sources.items():
                if not (isinstance(source, Scope) and _cte_of(source) is None):
                    continue
                body = source.expression
                outside = {t.alias_or_name.lower() for t in ast.find_all(exp.Table) if not _within(t, body)}
                if _reads_outer(body, visible, outside, dialect):
                    found.add(id(body))
    except Exception as exc:  # noqa: BLE001 -- unresolvable: read no derived subquery, the safe side
        logger.debug("fan-out check reads no derived subquery: %s", exc)
        return None
    return frozenset(found)


def _scope_sources(scope, visible: dict[str, set[str]], facts: KeyFacts,
                   lateral: Callable[[exp.Expression], bool] = lambda body: False):
    """A scope's sources for the walk: its base tables (`_sources`), and each derived table its FROM and joins read
    that aggregates or de-duplicates (`_derived_grain`), under an object id no table has, with its output columns as
    its visible ones (M539). Returns (sources, visible, derived), `derived` mapping each such id to its grain. `_walk`
    then reads one only as a leaf: keyed to exactly one other table, a base table."""
    sources = _sources(scope, visible)
    seen = dict(visible)
    derived: dict[str, _DerivedGrain] = {}
    # `selected_sources`, not `sources`: a scope also sees every CTE of its statement, read or not, and a correlated
    # subquery's correlation would read as a join to one it never selects.
    try:
        selected = list(scope.selected_sources.items())
    except Exception as exc:  # noqa: BLE001 -- sqlglot cannot resolve them (two unnamed subqueries, say)
        logger.debug("fan-out check reads no derived table here, its sources did not resolve: %s", exc)
        return sources, seen, derived  # the base tables alone, as before
    if any(isinstance(src, exp.Table) and _folds_onto_a_cte(src) for _, (_, src) in selected):
        # A table an engine folding names reads as a CTE of that name: its counts are not the rows the walk meets,
        # so no derived table is read beside it.
        return sources, seen, derived
    for alias, (node, source) in selected:
        if not _plain_reference(node, source):
            continue  # a sample, pivot or limit on the reference or its body's parentheses: its rows are not its grain's
        if alias.lower() in sources:
            continue  # folds onto a table's alias (`"P"` beside `p`): the table keeps its place
        if _renames_columns(node, source):
            continue  # `AS p(a, b)` or `WITH p(a, b)`: its outputs are not the names its SELECT gives them
        if isinstance(source, Scope) and _cte_of(source) is None and lateral(source.expression):
            continue  # an implicit lateral, evaluated once per joining row (`_laterals`): no grain of its own
        if isinstance(source, Scope) and (grain := _derived_grain(source, visible, facts)) is not None:
            definition = _cte_of(source) or node.parent
            every, read = _read_beside(scope.expression, alias.lower(), definition, {a.lower() for a, _ in selected})
            grain = replace(grain, read_beside=read, reads_every_output=every,
                            natural=any(str(j.args.get("method") or "").upper() == "NATURAL"
                                        for j in scope.expression.args.get("joins") or []))
            sid = _DERIVED + alias.lower()
            sources[alias.lower()] = sid
            seen[sid] = set(grain.columns)
            derived[sid] = grain
    return sources, seen, derived


def _read_beside(select: exp.Expression, alias: str, definition, tables: set[str]) -> tuple[bool, frozenset[str]]:
    """What `select` reads of the derived table `alias` outside its `definition` (M539), as (whether it reads every
    output; the names it reads). Every output is read by the whole row, a `COLUMNS(...)`, or a star inside any
    expression (`ROW(d.*)`), anywhere, and by a projected star (`d.*`, `*`) where the SELECT groups. A column is read
    by the first part of its qualifier: `d.k` and `d.s.f` (a struct field) read k and s; a bare `k` reads k, and
    `s.f` reads s unless s is one of `tables`, the sources the scope itself selects. Names match by name alone, so a
    column of another table, or a qualifier only a nested subquery defines, is read too: the safe side, which can only
    leave a repeat unproved. Reads count in any clause, aggregate or nested subquery, and each name a USING lists. A read of a column other than the join's key may pin it and leave a
    key one row; a read of the key itself narrows nothing the join does not, as for a base table (an anti-join on it is
    read as no base table's is either)."""
    every = False
    other: set[str] = set()
    grouped = select.args.get("group") is not None
    if grouped and any(isinstance(e, exp.Star) for e in select.expressions):
        every = True
    if any(not (definition is not None and _within(c, definition)) for c in select.find_all(exp.Columns)):
        every = True  # `COLUMNS('^v$')`, `COLUMNS(d.*)`: outputs chosen by pattern
    tables = tables - {alias}
    for col in select.find_all(exp.Column):
        if definition is not None and _within(col, definition):
            continue
        parts = [q.name.lower() for q in (col.args.get(k) for k in ("catalog", "db", "table")) if q is not None and q.name]
        if parts and parts[0] != alias:
            if parts[0] not in tables:
                other.add(parts[0])  # `s.f`: a field of a column s, perhaps d's
            continue
        if isinstance(col.this, exp.Star):
            if parts[1:]:
                other.add(parts[1])  # `d.s.*`: every field of d's column s
            elif grouped or col.parent is not select:
                every = True  # `d.*` grouped on, or inside an expression (`ROW(d.*)`): every output
            continue
        if parts[1:]:
            other.add(parts[1])  # `d.s.f`: a field of d's column s
            continue
        qualifier = parts[0] if parts else ""
        if not qualifier and col.name.lower() == alias:
            # The whole row `d`, which pins every column wherever it is compared, or a column of d named like d,
            # which the engine reads first: read as both.
            every = True
        other.add(col.name.lower())
    for join in select.args.get("joins") or []:
        other.update(ident.name.lower() for ident in join.args.get("using") or [])
    return every, frozenset(other)


def _reads_outer(body: exp.Expression, visible: dict[str, set[str]], outside: set[str], dialect: str | None) -> bool:
    """Whether a derived subquery's SELECT `body` may read the row of the scope joining it: an implicit lateral,
    evaluated once per joining row, which no grain of its own describes. Asked of sqlglot's own resolver, not read
    here: `body` is qualified as a statement of its own (`_standalone`), with the CTEs it reads and the columns
    `visible` gives each table it names, so a column that resolves only to the joining row does not resolve at all.
    Outer, then, where that fails, or leaves a bare name that is no output of its own SELECT (sqlglot does not check
    one in HAVING or QUALIFY: `HAVING cid > 1`); where a qualifier names an item `outside` the body and none inside it
    (`s.k`, the joining row's s, though the body's table has a column s); where an aggregate in its SELECT list (no
    window) reads one of its own outputs' aliases (a name sqlglot, qualifying without expanding aliases, does not
    resolve to its own sources): DuckDB reads a joining-row column of that name there, and with none does not bind the
    query (`f.id AS n, SUM(f.v * n)`; outside an aggregate, and in the clauses this does not read, the binding is
    taken as sqlglot's); where it has a PIVOT or UNPIVOT, which turns sqlglot's check off; or where a
    FROM or JOIN item is a table function (`range(c.n) t`, an UNNEST; VALUES aside), whose arguments may read the
    joining row and beside which sqlglot reads `c.id` as a field of its output.

    Where sqlglot's resolver does not resolve a column within it for any reason (a table `visible` does not give, a
    catalog whose tables sqlglot cannot nest alike, a name sqlglot normalizes otherwise than the engine), it reads the
    subquery as outer and leaves it unread, as the guard read every derived table before it had a grain: a refusal its
    grain would give is lost. Where sqlglot resolves a name the engine binds otherwise, it may read a lateral as its
    own; the checks above narrow that to the shapes they name (aliases, pivots, table functions). Asked only on an
    engine that runs an implicit lateral (`_laterals`)."""
    if body.find(exp.Pivot) is not None or any(
            not isinstance(u, exp.Values) and isinstance(u.parent, (exp.From, exp.Join)) for u in body.find_all(exp.UDTF)
    ) or any(isinstance(t.this, exp.Func) for t in body.find_all(exp.Table)):
        return True  # a VALUES row that reads the joining row does not resolve below
    inside = {t.alias_or_name.lower() for t in body.find_all(exp.Table)}
    inside |= {q.alias.lower() for q in body.find_all(exp.Subquery) if q.alias}
    for col in body.find_all(exp.Column):
        parts = [q.name.lower() for q in (col.args.get(k) for k in ("catalog", "db", "table")) if q is not None and q.name]
        if parts and parts[0] in outside and parts[0] not in inside:
            return True
    statement = _standalone(body)
    if statement is None:
        return True
    schema: dict = {}
    for table in statement.find_all(exp.Table):
        if (object_id := _visible_table(table, visible)) is not None:
            alias = table.args.get("alias")
            if alias is not None and 0 < len(alias.columns) < len(visible[object_id]):
                return True  # `f AS ff(id)` renames by position, which `visible` does not keep: cannot tell
            node = schema
            for part in (table.catalog, table.db):
                if part:
                    node = node.setdefault(part, {})
            node[table.name] = {c: "TEXT" for c in sorted(visible[object_id])}
    unexpanded = statement.copy()
    dialect = dialect or "duckdb"  # asked as the engine that runs an implicit lateral binds names (`_laterals`)
    try:
        qualified = qualify(statement, schema=schema or None, dialect=dialect, quote_identifiers=False,
                            validate_qualify_columns=True)
        # Alias references left as written: every name its own sources supply (through a CTE, a star or a column list)
        # comes back qualified, so a name still bare in a SELECT list or GROUP BY is one of its outputs' aliases.
        unexpanded = qualify(unexpanded, schema=schema or None, dialect=dialect, quote_identifiers=False,
                             expand_alias_refs=False, validate_qualify_columns=False)
    except Exception:  # noqa: BLE001 -- a column that resolves to nothing within it, or a schema sqlglot rejects
        return True
    for select in unexpanded.find_all(exp.Select):
        if any(not col.table and not isinstance(col.this, exp.Star)
               and col.find_ancestor(exp.Select) is select and _in_plain_aggregate(col, select)
               for e in select.expressions for col in e.find_all(exp.Column)):
            return True  # `f.id AS n, SUM(f.v * n)`: DuckDB reads the joining row's n there, sqlglot the alias
    for col in qualified.find_all(exp.Column):
        if not col.table and not isinstance(col.this, exp.Star):
            select = col.find_ancestor(exp.Select)
            if select is None or col.name.lower() not in {n.lower() for n in select.named_selects}:
                return True
    return False


def _orders_plainly(order: exp.Order | None) -> bool:
    """Whether an ORDER BY (or none) only reorders rows: no key holds a set-returning expression (`ORDER BY UNNEST([])`
    can remove them, as Postgres's `generate_series` can) or a function sqlglot does not know, which could be one."""
    return order is None or not any(key.find(exp.UDTF, exp.ExplodingGenerateSeries, exp.Anonymous)
                                    for key in order.expressions)


def _in_plain_aggregate(col: exp.Column, select: exp.Select) -> bool:
    """Whether `col` is read inside an aggregate of `select` that no window wraps."""
    agg = col.find_ancestor(exp.AggFunc, exp.Select)
    return isinstance(agg, exp.AggFunc) and not isinstance(agg.find_ancestor(exp.Window, exp.Select), exp.Window)


def _standalone(body: exp.Expression) -> exp.Expression | None:
    """A copy of a derived subquery's SELECT as a statement of its own: with each CTE in its reach that it reads,
    directly or through another (matched by a name an engine folding identifiers matches). In reach: every CTE of a
    WITH around it, but of the WITH holding it in one of its CTEs only those before that one; a nearer WITH's shadows a
    farther one's, and is placed after the CTEs of its own WITH that it may read; its own WITH's CTEs come last. None
    where a CTE it reads reads a name a WITH nearer than that CTE's redefines: flattened into one WITH, that read
    would bind the nearer one."""
    scoped: list[tuple[str, exp.CTE, bool, int]] = []
    deepest: dict[str, int] = {}
    withs = []
    node = body.parent
    while node is not None:
        if (with_ := node.args.get("with_")) is not None:
            withs.append(with_)
        node = node.parent
    for depth, with_ in enumerate(reversed(withs)):  # farthest first, so a nearer name replaces a farther one
        ctes = list(with_.expressions)
        holder = next((i for i, cte in enumerate(ctes) if _within(body, cte)), len(ctes))
        for cte in ctes[:holder]:
            name = cte.alias.lower()
            scoped = [entry for entry in scoped if entry[0] != name]
            scoped.append((name, cte, bool(with_.args.get("recursive")), depth))
            deepest[name] = depth
    by_name = {name: (cte, depth) for name, cte, _, depth in scoped}
    wanted: set[str] = set()
    pending = [t.name.lower() for t in body.find_all(exp.Table)]
    while pending:
        name = pending.pop()
        if name in by_name and name not in wanted:
            wanted.add(name)
            cte, depth = by_name[name]
            reads = [t.name.lower() for t in cte.find_all(exp.Table)]
            if any(deepest.get(read, -1) > depth for read in reads):
                return None  # `x AS (SELECT * FROM f)` beside a nearer WITH's f: cannot tell
            pending += reads
    statement = body.copy()
    if wanted:
        # Before its own WITH's, which sqlglot reads in place of a same-named one ahead of them
        own = statement.args.get("with_")
        ctes = [cte.copy() for name, cte, _, _ in scoped if name in wanted]
        recursive = any(r for name, _, r, _ in scoped if name in wanted) or bool(
            own is not None and own.args.get("recursive"))  # `WITH RECURSIVE s`: s reads itself
        statement.set("with_", exp.With(expressions=ctes + (list(own.expressions) if own is not None else []),
                                        recursive=recursive))
    return statement


def _within(node: exp.Expression, ancestor: exp.Expression) -> bool:
    while node is not None:
        if node is ancestor:
            return True
        node = node.parent
    return False


def _plain_reference(node: exp.Expression, source) -> bool:
    """Whether a derived table's reference is plain: a CTE named with no sample or pivot on it, or a subquery, where
    every pair of parentheses around its SELECT carries nothing but an alias or an ORDER BY that only reorders rows
    (`_orders_plainly`) (not `((SELECT ...)) AS x TABLESAMPLE`, nor a CTE's `((SELECT ...) LIMIT 1)`, whose limit is
    outside the SELECT the grain reads)."""
    if isinstance(node, exp.Table) and not {arg for arg, value in node.args.items() if value} <= _PLAIN_TABLE_ARGS:
        return False
    wrapper = (source.expression if isinstance(source, Scope) else node).parent
    while isinstance(wrapper, exp.Subquery):
        args = {arg for arg, value in wrapper.args.items() if value}
        if not args <= {"this", "alias", "order"} or not _orders_plainly(wrapper.args.get("order")):
            return False  # `ORDER BY UNNEST([])` can remove rows
        wrapper = wrapper.parent
    return True


def _renames_columns(node: exp.Expression, source) -> bool:
    """Whether a derived table's reference or its CTE carries a column list, renaming its outputs by position."""
    lists = [node.args.get("alias")]
    wrapper = node.parent
    while isinstance(wrapper, exp.Subquery):  # a subquery's source is its SELECT; the alias is on a wrapper
        lists.append(wrapper.args.get("alias"))
        wrapper = wrapper.parent
    if (cte := _cte_of(source)) is not None:
        lists.append(cte.args.get("alias"))
    return any(alias is not None and alias.args.get("columns") for alias in lists)


def _cte_of(source) -> exp.CTE | None:
    """The CTE a derived table's scope defines, through any parentheses around its body (`WITH d AS ((SELECT ...))`)."""
    node = source.expression.parent if isinstance(source, Scope) else None
    while isinstance(node, exp.Subquery):
        node = node.parent
    return node if isinstance(node, exp.CTE) else None


def _key_unique(facts: KeyFacts, derived, table: str, key: tuple[str, ...]) -> bool | None:
    """`_unique` for a base table; a derived table's own grain for one the walk reads as a source."""
    grain = derived.get(table) if derived else None
    return grain.unique_on(key) if grain is not None else _unique(facts, table, key)


def _sources(scope, visible: dict[str, set[str]]) -> dict[str, str]:
    """A scope's base tables: alias (lowercased) -> visible object id, for each table `visible`
    names exactly once."""
    sources: dict[str, str] = {}
    for alias, source in scope.sources.items():
        if isinstance(source, exp.Table) and (table := _visible_table(source, visible)) is not None:
            sources[alias.lower()] = table
    return sources


@dataclass(frozen=True)
class _DerivedGrain:
    """The grain of a derived table that aggregates or de-duplicates, read from its own SELECT (M539): which of its
    output columns hold each value once. `unique_on` answers as `_unique` does for a base table, True, False or None
    (unknown, which never fires), by these rules in order:

    1. unique on a key that covers every grouping expression, where every output is a grouping expression or an
       aggregate (one output row per group), or on one that covers every output of a `SELECT DISTINCT`;
    2. unique where it reads one plain base table, with no join, that holds the key once, and no output or subtotal
       adds a row: grouping only merges rows, so a key held once stays once (`GROUP BY customer_id, customer_name`);
    3. repeats on a one-column key j where it groups one plain base table with no filter, limit, DISTINCT or subtotal,
       j has no null, and some other grouping column has more distinct values than j: every value of that column is
       in some group, so there are more groups than j values, and some j value has two (the pigeonhole principle);
    4. unknown otherwise.

    It is read by allow-list: a clause or a table form these rules do not name (a sample, a pivot, a lateral, a time
    travel) makes the base-table rules unknown, or the SELECT no grain at all. The counts are the profile's whole-table
    counts (`KeyFacts.counts`), as every fact this guard reads is.
    """

    columns: frozenset[str]  # its output names, lowercased
    groupings: tuple[tuple[frozenset[str], ...], ...]  # each a set of expressions, by the output names carrying them
    base: str | None  # the one plain base table it reads with no join, where a base-table rule may apply
    of_base: dict[str, str]  # output name -> the base table's column it projects unchanged, in the snapshot's spelling
    keeps_base_rows: bool  # rule 2 applies: no output or subtotal adds a row to what grouping leaves
    grouped_base: tuple[str, ...] | None  # rule 3 applies: each grouping expression's base column
    facts: KeyFacts = field(compare=False, repr=False)
    # What the scope that joins it reads of it outside its definition (`_read_beside`), where the walk sets it; None
    # read alone. Rule 3 fires only where that is no column but the key, and no NATURAL join may read one.
    read_beside: frozenset[str] | None = None
    reads_every_output: bool = False  # the whole row, a COLUMNS(...), a star inside an expression, or one grouped on
    natural: bool = False

    def unique_on(self, key: tuple[str, ...]) -> bool | None:
        wanted = {k.lower() for k in key}
        if not wanted or not wanted <= self.columns:
            return None
        if any(all(names & wanted for names in grouping) for grouping in self.groupings):
            return True
        if self.keeps_base_rows and wanted <= set(self.of_base) and _unique(
                self.facts, self.base, tuple(self.of_base[k] for k in sorted(wanted))) is True:
            return True
        # Rule 3 counts groups over the whole table, so it holds only where nothing the scope does can narrow the
        # table's other columns: any read of one (a filter, a join on it, a grouping, a correlated subquery) may pin
        # it and leave a key one row. Proved only in that plainest shape; unknown otherwise.
        plain = (not self.natural and not self.reads_every_output
                 and not ((self.read_beside or frozenset()) - wanted) & self.columns)
        if len(wanted) == 1 and self.grouped_base is not None and plain:
            j = self.of_base.get(next(iter(wanted)))
            counts = getattr(self.facts, "counts", {})
            held = counts.get((self.base, j)) if j in self.grouped_base else None
            if held is not None and held[1] == 0 and any(
                    x != j and (other := counts.get((self.base, x))) is not None and other[0] > held[0]
                    for x in self.grouped_base):
                return False
        return None


# The SELECT clauses a derived grain is read through; any other one set (a sample, a lateral, a pivot, a hint) is a
# form the rules do not name, and the SELECT is not read as a grain. And the parts of a plain table reference.
_GRAIN_SELECT_ARGS = frozenset({"expressions", "from_", "joins", "group", "distinct", "where", "having", "qualify",
                                "limit", "offset", "order", "with_"})
_PLAIN_TABLE_ARGS = frozenset({"this", "db", "catalog", "alias"})
_ROW_KEEPING = ("where", "having", "qualify", "limit", "offset")


def _derived_grain(scope, visible: dict[str, set[str]], facts: KeyFacts) -> _DerivedGrain | None:
    """The grain of the SELECT `scope` reads, as a derived table, or None where it neither groups nor is
    `SELECT DISTINCT`, carries a clause the rules do not name, or has an output that cannot be named (a star): not
    read as an aggregating derived table, and left as the walk leaves it today. The base table is the one the scope
    resolves its FROM to, so a CTE named like a table is never that table."""
    select = scope.expression
    if not isinstance(select, exp.Select):
        return None
    distinct = select.args.get("distinct")
    group = select.args.get("group")
    if group is None and distinct is None:
        return None
    if any(value not in (None, [], False) and arg not in _GRAIN_SELECT_ARGS for arg, value in select.args.items()):
        return None
    if not _orders_plainly(select.args.get("order")):
        return None  # `ORDER BY UNNEST([])` can remove rows
    outputs = select.expressions
    if any(isinstance(u := e.unalias(), exp.Star) or (isinstance(u, exp.Column) and isinstance(u.this, exp.Star))
           for e in outputs):
        return None  # a bare or qualified star: outputs this cannot name (`COUNT(*)` is not one)
    frm = select.args.get("from_")
    node = frm.this if frm is not None else None
    alias = node.args.get("alias") if isinstance(node, exp.Table) else None
    plain_table = (isinstance(node, exp.Table) and isinstance(scope.sources.get(node.alias_or_name), exp.Table)
                   and {arg for arg, value in node.args.items() if value} <= _PLAIN_TABLE_ARGS
                   and not (alias is not None and alias.args.get("columns"))  # `t AS a(u, x, k)` renames columns
                   and not _folds_onto_a_cte(node))
    base = _visible_table(node, visible) if plain_table and not select.args.get("joins") else None
    base_alias = node.alias_or_name.lower() if base is not None else None

    def base_column(e: exp.Expression) -> str | None:
        if base is None or not isinstance(e, exp.Column) or (e.table and e.table.lower() != base_alias):
            return None
        return _spelling(e.name, visible.get(base, ()))

    def canon(e: exp.Expression) -> str:
        column = base_column(e)
        if column is not None:
            return f"base:{column.lower()}"
        # Identifiers fold, literals do not: `k = 'A'` and `k = 'a'` are two groups.
        return e.copy().transform(lambda n: exp.to_identifier(n.name.lower())
                                  if isinstance(n, exp.Identifier) and not n.quoted else n).sql(dialect="duckdb")

    named = [(e.alias_or_name.lower(), e.unalias()) for e in outputs]
    if len({name for name, _ in named}) < len(named):
        return None  # two outputs of one name: a key naming it is ambiguous
    of_base = {name: column for name, e in named if (column := base_column(e)) is not None}
    by_canon: dict[str, set[str]] = {}
    for name, e in named:
        by_canon.setdefault(canon(e), set()).add(name)

    subtotals = group is not None and (bool(_subtotal_forms(group))
                                       or any(isinstance(e, _SUBTOTAL_FORMS) for e in group.expressions))
    exprs: list[exp.Expression] | None = None
    if group is not None and not subtotals:
        # A position or ALL is read only where it names a plain column: an expression it takes in (an `unnest`, say)
        # may not be a grouping the engine applies at all, and may add rows.
        exprs = []
        for e in group.expressions:
            if isinstance(e, exp.Literal) and e.is_int and 1 <= int(e.this) <= len(outputs):
                e = outputs[int(e.this) - 1].unalias()
                if not isinstance(e, exp.Column):
                    exprs = None
                    break
            exprs.append(e)
        if exprs is not None and group.args.get("all"):
            taken = [e for _, e in named if not e.find(exp.AggFunc)]
            exprs = exprs + taken if all(isinstance(e, exp.Column) for e in taken) else None
    grouped_canons = {canon(e) for e in exprs} if exprs is not None else set()
    # Grouped, every output a grouping expression or an aggregate: nothing after the grouping adds a row.
    group_outputs_ok = exprs is not None and all(canon(e) in grouped_canons or isinstance(e, exp.AggFunc)
                                                 for _, e in named)

    groupings: list[tuple[frozenset[str], ...]] = []
    if group_outputs_ok and exprs:
        groupings.append(tuple(frozenset(by_canon.get(canon(e), ())) for e in exprs))
    plain_distinct = distinct is not None and distinct.args.get("on") is None
    if plain_distinct:
        groupings.append(tuple(frozenset({name}) for name, _ in named))  # DISTINCT dedups the output itself

    # Every output a plain base column or an aggregate: nothing it projects adds a row (grouped outputs that check out
    # also imply no subtotal form).
    plain_outputs = all(name in of_base or isinstance(e, exp.AggFunc) for name, e in named)
    keeps_base_rows = base is not None and plain_outputs and (group_outputs_ok if group is not None else True)
    # Rule 3 counts groups, so the output rows must be exactly the groups: grouped with nothing after it that removes
    # a row (a DISTINCT over a GROUP BY may), or a plain DISTINCT over plain columns, which groups by its outputs.
    grouped_base = None
    if base is not None and not any(select.args.get(a) is not None for a in _ROW_KEEPING):
        if group is not None and group_outputs_ok and exprs and distinct is None:
            columns = [base_column(e) for e in exprs]
        elif group is None and plain_distinct:
            columns = [base_column(e) for _, e in named]
        else:
            columns = [None]
        grouped_base = tuple(columns) if columns and None not in columns else None
    return _DerivedGrain(columns=frozenset(name for name, _ in named), groupings=tuple(groupings), base=base,
                         of_base=of_base, keeps_base_rows=keeps_base_rows, grouped_base=grouped_base, facts=facts)


def _reads_every_source(nodes: list[exp.Expression], sources: dict[str, str],
                        visible: dict[str, set[str]]) -> bool:
    """Whether the walk's sources are exactly the FROM tree's, `nodes`: each a table `visible`
    names once, under an alias no other source has. A derived table left unmerged, a table
    `visible` names twice or not at all, or two aliases that fold to one would otherwise leave the
    tables beside it read as on their grain."""
    expected: dict[str, str | None] = {}
    for node in nodes:
        alias = node.alias_or_name.lower()
        if alias in expected:
            return False  # two sources under one alias: `_sources` folds them as this does, to one
        expected[alias] = _visible_table(node, visible) if isinstance(node, exp.Table) else None
    return expected == sources  # `sources` holds no None: a source it lacks is unread


def _folds_onto_a_cte(table: exp.Table) -> bool:
    """Whether a table sqlglot reads as a base table may be a CTE of its statement to the engine: a name matching a
    CTE's but for case (`FROM f` beside `WITH F AS ...`), which an engine folding identifiers reads as the CTE. A name
    matching exactly sqlglot has resolved already. Any other match counts, qualified or not, visible to the table or
    not, in the CTE's own body or not, quoted or not, on any engine: the safe side, which leaves the derived table no
    base."""
    return any(cte.alias != table.name and cte.alias.lower() == table.name.lower()
               for cte in table.root().find_all(exp.CTE))


def _visible_table(table: exp.Table, visible: dict[str, set[str]]) -> str | None:
    """The object id of the one table in `visible` a table node names, or None."""
    hits = [t for t in visible if names_one_object(object_key(table), [t])]
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class _Walk:
    """One SELECT's join, read for which of its tables it repeats: the walk `check_fanout` and
    `tables_off_their_grain` share.

    `sources` is the scope's tables (alias -> object id) less a SEMI/ANTI right side; `owner` the
    alias a column belongs to, or None where it cannot tell; `dup` each alias a walk outward from
    it finds repeated, with the alias it is repeated by and that table's key; `keyed` the aliases
    keyed to every other table; `unsure` each alias a walk outward from it finds entering another
    table by a key not known to be unique there, with that table and key, and whether the key has
    a uniqueness profile at all (its `_key_unique`, None or False).
    """

    sources: dict[str, str]
    owner: Callable[[exp.Column], str | None]
    dup: dict[str, tuple[str, tuple[str, ...]]]
    keyed: frozenset[str]
    unsure: dict[str, tuple[str, tuple[str, ...], bool | None]]


def _walk(select: exp.Select, sources: dict[str, str], visible, facts: KeyFacts, *,
          conjunct_keys: bool = False, derived=None) -> _Walk:
    """The join of `select`, walked. With `conjunct_keys`, a key pair is read only from an equality
    that is a top-level conjunct of an ON or WHERE. `derived` maps a derived table's object id in
    `sources` to its grain (`_scope_sources`), which answers its uniqueness."""
    sources = dict(sources)  # a SEMI/ANTI right side is dropped from it below

    def owner(col: exp.Column) -> str | None:
        if col.table:
            alias = col.table.lower()
            return alias if alias in sources else None
        # A bare name is read against the base tables only, as before derived tables were sources (M539): an ON
        # binds before a later derived table joins, so that table's outputs cannot make the name ambiguous. A
        # derived table's column is read where the query qualifies it.
        hits = [a for a, t in sources.items() if not (derived and t in derived)
                and _spelling(col.name, visible.get(t, ())) is not None]
        return hits[0] if len(hits) == 1 else None

    # alias pair (sorted) -> [(left column, right column)], in the snapshot's spelling
    pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}
    # (a, b): each `a` row meets at most one `b` row, whatever b's key -- `b` is an ASOF right side
    at_most_one: set[tuple[str, str]] = set()

    def add(a: str, a_col: str, b: str, b_col: str, asof: str | None = None) -> None:
        if a == b:
            return
        a_name = _spelling(a_col, visible.get(sources[a], ()))
        b_name = _spelling(b_col, visible.get(sources[b], ()))
        if a_name is None or b_name is None:
            return
        key, pair = ((a, b), (a_name, b_name)) if a < b else ((b, a), (b_name, a_name))
        cols = pairs.setdefault(key, [])
        # `ON c.k = p.k WHERE c.k = p.k` is one key. Recorded twice, it read as a two-column
        # composite the profile cannot settle, and the check went silent.
        if pair not in cols:
            cols.append(pair)
        if asof in (a, b):
            at_most_one.add((b, a) if asof == a else (a, b))

    # (condition, its ASOF right side, the aliases it can FILTER -- None for all). A conjunct in
    # an outer join's ON removes no row of the preserved side: `LEFT JOIN x ON ... AND
    # d.is_current = 1` still joins every history row of `d`, and reading it as a filter on `d`
    # approved an inflated sum. WHERE and an inner ON filter every alias; a LEFT JOIN's ON only
    # its right side; a RIGHT or FULL JOIN's ON none.
    conditions: list[tuple[exp.Expression, str | None, set[str] | None]] = []
    # conditions' index -> the aliases a key read from that outer join's ON must include, under
    # `conjunct_keys`: the table the join brings in. The ON cannot filter the tables it keeps, so an
    # equality between two of them joins nothing.
    keys_with: dict[int, set[str]] = {}
    # Under `conjunct_keys`: the tables a LEFT or FULL JOIN brings in. Such a join keeps every row of
    # the tables before it, matched or not, so its ON bounds how many of the new table's rows each
    # of theirs meets, but joins none of them to another: a walk reaching the new table from one of
    # them stops there toward the others (`reached`). A RIGHT JOIN's ON filters the tables before it.
    kept_whole: set[str] = set()
    # USING binds to the tables LEFT of the join, and after `a JOIN b USING (k)` the merged `k`
    # equals both `a.k` and `b.k` -- so a later `JOIN c USING (k)` is an edge to each of them.
    # Binding to "the one other table with that column" instead refuses nothing on a three-way
    # USING chain, where every table has it.
    def source_alias(node: exp.Expression) -> str | None:
        # A join side's alias: a table's, or a derived table's the walk reads as a source (M539). A subquery whose
        # alias folds onto a table's (`"P"` beside `p`) is neither: its join is no join of that table.
        alias = node.alias_or_name.lower()
        if isinstance(node, exp.Table):
            return alias
        return alias if sources.get(alias, "").startswith(_DERIVED) else None

    frm = select.args.get("from_")
    earlier = [first] if frm and (first := source_alias(frm.this)) is not None else []
    for join in select.args.get("joins") or []:
        right = source_alias(join.this)
        if str(join.args.get("kind") or "").upper() in {"SEMI", "ANTI"}:
            # Each left row is kept or dropped once, and no right row reaches the result: no edge,
            # and no table of this join. Left in `sources`, it could never be repeated, and the
            # every-table COUNT rule could never fire past it.
            sources.pop(right, None)
            continue
        # ASOF matches each left row to at most one right row, so the left never fans into it --
        # but one right row can meet many left rows, and that direction stays an edge.
        asof = right if str(join.args.get("method") or "").upper() == "ASOF" else None
        if join.args.get("on") is not None:
            side = str(join.args.get("side") or "").upper()
            filters = None if not side else {right} if side == "LEFT" and right else set()
            if side:
                keys_with[len(conditions)] = {right} if right else set()
            if conjunct_keys and side in ("LEFT", "FULL") and right:
                kept_whole.add(right)
            conditions.append((join.args["on"], asof, filters))
        for ident in join.args.get("using") or []:
            if right not in sources:
                continue
            for left in earlier:
                if left in sources and _spelling(ident.name, visible.get(sources[left], ())):
                    add(left, ident.name, right, ident.name, asof)
        if right is not None:
            earlier.append(right)
    if select.args.get("where") is not None:
        conditions.append((select.args["where"].this, None, None))

    def conjuncts(e: exp.Expression):
        e = e.unnest()  # flatten() unwraps parentheses inside the AND chain itself
        return e.flatten() if isinstance(e, exp.And) else [e]

    for at, (condition, asof, _) in enumerate(conditions):
        # With `conjunct_keys` (own grain), a key pair is read only from a top-level conjunct, and
        # from an outer join's ON only where it joins the table that join brings in.
        equalities = ([c for c in conjuncts(condition) if isinstance(c, exp.EQ)] if conjunct_keys
                      else condition.find_all(exp.EQ))
        for eq in equalities:
            if eq.find_ancestor(exp.Select) is not select:
                continue  # inside a subquery: its columns belong to another scope
            left, right_col = eq.left, eq.right
            if isinstance(left, exp.Column) and isinstance(right_col, exp.Column):
                lo, ro = owner(left), owner(right_col)
                if conjunct_keys and at in keys_with and not {lo, ro} & keys_with[at]:
                    continue
                if lo and ro:
                    add(lo, left.name, ro, right_col.name, asof)

    # A derived table is read only as a leaf (M539): keyed to exactly one other table, a base table. Joined to two or
    # more it opens a second path through the join, and which path a walk takes first would decide the verdict; joined
    # by no key, by an expression, or only to another derived table, it is no table the rules can weigh. Any such is
    # read no further than before it was a source: its columns have no owner, and it is no table of the join a rule
    # waits on (every table repeated, or keyed to all).
    if derived:
        neighbours: dict[str, set[str]] = {a: set() for a in sources}
        for a, b in pairs:
            neighbours[a].add(b)
            neighbours[b].add(a)
        for alias in [a for a, t in sources.items() if t in derived and not (
                len(neighbours[a]) == 1 and sources[next(iter(neighbours[a]))] not in derived)]:
            sources.pop(alias)
        pairs = {k: v for k, v in pairs.items() if k[0] in sources and k[1] in sources}

    # alias -> the columns an as-of filter in this scope narrows it by. Uniqueness is read
    # table-wide, so a versioned table joined as of the fact's date (`o.day BETWEEN d.valid_from
    # AND d.valid_to`) was refused, and every repair that kept the join was refused again until
    # the question deferred. A BETWEEN whose bounds are two of the table's own columns, tested
    # against another table's value, is that join: it MAY leave one version per key, unknown,
    # and unknown never fires. Nothing wider: counting a flag (`is_current`), an equality or an
    # IS NULL let an ordinary binary filter (`is_returned = 'N'`) switch the guard off for an
    # inflated sum -- a silent wrong number where a refusal is a visible deferral -- and syntax
    # cannot tell a current-row flag from one. The DATA can: `pinned` below.
    narrowed: dict[str, set[str]] = {}
    # alias -> the columns a filter pins to one row per value, per the profile's partitions
    # (`Column.unique_within`): among the rows where `is_current = 1`, `customer_id` is unique, a
    # definite fact, not a guess -- while among the rows where `is_returned = 0`, `product_id`
    # still repeats and nothing is recorded. A snapshot without partitions pins nothing.
    partitions = getattr(facts, "partitions", {})
    pinned: dict[str, set[str]] = {}

    for condition, _, filters in conditions:
        for c in conjuncts(condition):
            if not isinstance(c, exp.Between):
                col, labels = _partition_filter(c)
                alias = owner(col) if col is not None and col.find_ancestor(exp.Select) is select \
                    else None
                if alias is None or (filters is not None and alias not in filters):
                    continue
                name = _spelling(col.name, visible.get(sources[alias], ()))
                if labels is _TRUTHY:
                    labels = _truthy_label(partitions, sources[alias], name)
                for label in labels:
                    unique = partitions.get((sources[alias], name, label))
                    if unique:
                        pinned.setdefault(alias, set()).update(u.lower() for u in unique)
                continue
            bounds, tested = [c.args.get("low"), c.args.get("high")], c.this
            if not all(isinstance(x, exp.Column) and x.find_ancestor(exp.Select) is select
                       for x in [*bounds, tested]):
                continue
            owners = {owner(x) for x in bounds}
            if len(owners) != 1 or None in owners or owner(tested) in owners | {None}:
                continue
            alias = owners.pop()
            if filters is not None and alias not in filters:
                continue
            names = [_spelling(x.name, visible.get(sources[alias], ())) for x in bounds]
            if None not in names:
                narrowed.setdefault(alias, set()).update(n.lower() for n in names)

    def repeats(alias: str, key: tuple[str, ...]) -> bool:
        if _key_unique(facts, derived, sources[alias], key) is not False:
            return False
        if {k.lower() for k in key} <= pinned.get(alias, set()):
            return False  # the filter leaves one row per key value, per the profile
        return not narrowed.get(alias, set()) - {k.lower() for k in key}

    adj: dict[str, list[str]] = {a: [] for a in sources}
    # a -> {b: b's key columns}: each `a` row meets MANY `b` rows, because b's key repeats
    fans_into: dict[str, dict[str, tuple[str, ...]]] = {a: {} for a in sources}
    for (a, b), cols in pairs.items():
        a_cols, b_cols = tuple(c[0] for c in cols), tuple(c[1] for c in cols)
        adj[a].append(b)
        adj[b].append(a)
        if repeats(b, b_cols) and (a, b) not in at_most_one:
            fans_into[a][b] = b_cols
        if repeats(a, a_cols) and (b, a) not in at_most_one:
            fans_into[b][a] = a_cols

    # a -> {b: b's key columns}: whether each `a` row meets at most one `b` row is not known, since
    # b's key is neither shown to repeat nor known unique (no profile, or a range narrows it). A key
    # is known unique where the profile says so, or a profiled partition pins it.
    unsure_into: dict[str, dict[str, tuple[str, ...]]] = {a: {} for a in sources}

    def known_unique(alias: str, key: tuple[str, ...]) -> bool:
        return (_key_unique(facts, derived, sources[alias], key) is True
                or {k.lower() for k in key} <= pinned.get(alias, set()))

    for (a, b), cols in pairs.items():
        a_cols, b_cols = tuple(c[0] for c in cols), tuple(c[1] for c in cols)
        if b not in fans_into[a] and (a, b) not in at_most_one and not known_unique(b, b_cols):
            unsure_into[a][b] = b_cols
        if a not in fans_into[b] and (b, a) not in at_most_one and not known_unique(a, a_cols):
            unsure_into[b][a] = a_cols

    place = {alias: at for at, alias in enumerate(earlier)}

    def reached(t: str):
        # Each edge (u, w) a walk outward from `t` takes, in order. A table in `kept_whole`, reached
        # from a table before it, is a dead end toward the tables before it; a table first reached
        # so, and later reached another way, is walked on from again.
        visited, stack = {t: False}, [(t, False)]  # alias -> reached only as such a dead end
        while stack:
            u, dead_end = stack.pop()
            for w in adj[u]:
                if dead_end and place[w] < place[u]:
                    continue
                w_dead_end = w in kept_whole and place[u] < place[w]
                if w in visited and (not visited[w] or w_dead_end):
                    continue
                yield u, w
                visited[w] = w_dead_end
                stack.append((w, w_dead_end))

    def multiplier(t: str, into=fans_into) -> tuple[str, tuple[str, ...]] | None:
        # Walk OUTWARD, asking of each edge only in the direction it is traversed. Testing every
        # visited table's edges -- including the one pointing back toward `t` -- charged the
        # policy row repeated per claim to the claim, and fired on a plain many-to-one AVG.
        return next(((w, into[u][w]) for u, w in reached(t) if w in into[u]), None)

    dup = {a: m for a in sources if (m := multiplier(a)) is not None}
    unsure: dict[str, tuple[str, tuple[str, ...], bool | None]] = {}
    for a in sources:
        if (met := multiplier(a, unsure_into)) is not None:
            w, key = met
            unsure[a] = (w, key, _key_unique(facts, derived, sources[w], key))

    def keyed_to_all(t: str) -> bool:
        return len({t} | {w for _, w in reached(t)}) == len(sources)

    return _Walk(sources, owner, dup, frozenset(a for a in sources if keyed_to_all(a)), unsure)


def _check_scope(select: exp.Select, sources: dict[str, str], visible, facts: KeyFacts, derived=None):
    walk = _walk(select, sources, visible, facts, derived=derived)
    if not walk.dup:
        return None
    owner, dup = walk.owner, walk.dup
    # A derived table is named in the refusal by the alias the query gives it.
    sources = {a: a if t.startswith(_DERIVED) else t for a, t in walk.sources.items()}

    # A table carries a term at its own grain only if it appears at most once per join row:
    # repeated by no walk AND keyed to every other table. Absence from `dup` alone proves nothing
    # for a table no key reaches -- CROSS JOIN, a comma, a range or an expression join -- and read
    # as proof, such a table excused an inflated term. An owner `owner()` cannot resolve -- a column
    # of a CTE or derived table the walk does not read as a source (`_scope_sources`, or left unread
    # by `_walk` as no leaf keyed to one base table), a bare name of a derived table's output, an
    # ambiguous bare name, any other qualifier -- counts as single: the pinned opaque limit.
    single = {a for a in sources if a not in dup and a in walk.keyed}

    def of_this_row(col: exp.Column) -> bool:
        # A nested scope's own columns -- `(SELECT MAX(rate) FROM fx)` -- are not values of this
        # row: read as owners they resolved to None, and None excused the term. A CORRELATED
        # reference to one of this scope's aliases is, and dropping it too left the subquery
        # ownerless and approved an inflated sum. An alias a nested SELECT defines itself shadows
        # ours. An unqualified nested column is dropped: SQL resolves it inside the nested scope
        # first and reaches this row only when the inner tables lack it, which this does not
        # look up -- so a BARE correlated reference is a known gap.
        inner = col.find_ancestor(exp.Select)
        alias = col.table.lower() if col.table else None
        if inner is not select and alias not in sources:
            return False
        while inner is not None and inner is not select:
            if alias in _defines(inner):
                return False
            inner = inner.find_ancestor(exp.Select)
        return inner is select

    summed: dict[str, None] = {}  # duplicated aliases whose values are aggregated, in order
    chasm: exp.Expression | None = None
    windowed = False
    for agg in select.find_all(exp.Sum, exp.Avg, exp.Count):
        if agg.find_ancestor(exp.Select) is not select:
            continue
        if isinstance(agg.this, exp.Distinct) or agg.args.get("distinct"):
            continue
        terms = [] if isinstance(agg, exp.Count) else value_terms(agg.this)
        if not terms:
            if chasm is None and set(dup) == set(sources):
                chasm = agg
            continue
        for term in terms:
            owners = list(dict.fromkeys(owner(col) for col in term if of_this_row(col)))
            if any(o in dup for o in owners) and not any(o is None or o in single for o in owners):
                summed.update(dict.fromkeys(o for o in owners if o in dup))
                window = agg.find_ancestor(exp.Window)
                windowed |= window is not None and window.find_ancestor(exp.Select) is select
    if summed:
        return _inflated(list(summed), sources, dup, select, windowed)
    if chasm is not None:
        return _counted_chasm(chasm, sources)
    return None


_TRUTHY = ["<truthy>"]  # a bare `F` or `F IS TRUE`; resolved by `_truthy_label`


def _truthy_label(partitions, table: str, column: str) -> list[str]:
    """Which partition a bare `F` or `F IS TRUE` picks: `=true` on a boolean column, `=1` on a
    0/1 flag, and nothing otherwise -- on values {1, 2} a bare `F` keeps both partitions, and
    reading it as `= 1` pinned a key the other partition repeats. The profile records every
    value's label, so the value set is known."""
    labels = {label for (t, c, label) in partitions if t == table and c == column}
    if labels and labels <= {"=true", "=false"}:
        return ["=true"]
    if labels and labels <= {"=0", "=1"}:
        return ["=1"]
    return []


def _partition_filter(c: exp.Expression) -> tuple[exp.Column | None, list[str]]:
    """The column a filter conjunct restricts, and the partition labels it may pick.

    `F = 1` -> `=1`; `F = 'Y'` -> `='Y'`; a bare `F` or `F IS TRUE` -> `_TRUTHY`, resolved against
    the column's profiled values (`_truthy_label`); `F IS NULL` -> `IS NULL`. Anything else picks
    no profiled partition.
    """
    if isinstance(c, exp.Column):
        return c, _TRUTHY
    if isinstance(c, exp.Is) and isinstance(c.this, exp.Column):
        if isinstance(c.expression, exp.Null):
            return c.this, ["IS NULL"]
        if isinstance(c.expression, exp.Boolean) and c.expression.this:
            return c.this, _TRUTHY
    if isinstance(c, exp.EQ):
        for col, value in ((c.left, c.right), (c.right, c.left)):
            if isinstance(col, exp.Column) and isinstance(value, exp.Boolean):
                return col, [partition_label(bool(value.this))]
            if isinstance(col, exp.Column) and isinstance(value, exp.Literal):
                if value.is_string:
                    return col, [partition_label(value.this)]
                try:
                    return col, [partition_label(Decimal(value.this))]
                except InvalidOperation:
                    return None, []
    return None, []


def _defines(select: exp.Select) -> set[str]:
    """The aliases a SELECT's own FROM and JOINs introduce, lowercased."""
    frm = select.args.get("from_")
    nodes = ([frm.this] if frm else []) + [j.this for j in select.args.get("joins") or []]
    return {n.alias_or_name.lower() for n in nodes}


def _grouping(select: exp.Select) -> list[str] | None:
    """The answer's grain as the query states it, or None when the query has no GROUP BY.

    Every grouping form counts: plain expressions (`GROUP BY 1` named by its column), ROLLUP,
    CUBE, GROUPING SETS, and DuckDB's `GROUP BY ALL` (every non-aggregate output). Reading only
    the plain list sent those to the one-overall-total advice, whose repair returns one figure
    where the question asked for one per group. A form this cannot name still comes back as []
    -- grouped, unnamed -- never as None.
    """
    group = select.args.get("group")
    if group is None:
        return None
    named = []
    for e in group.expressions:
        if isinstance(e, _SUBTOTAL_FORMS):
            continue  # newer sqlglot keeps these here; named below with the rest of their kind
        if isinstance(e, exp.Literal) and e.is_int and 1 <= int(e.this) <= len(select.expressions):
            e = select.expressions[int(e.this) - 1].unalias()
        named.append(e.sql())
    for node in _subtotal_forms(group):
        named += [c.sql() for c in node.find_all(exp.Column)]
    if group.args.get("all"):
        named += [e.unalias().sql() for e in select.expressions if not e.find(exp.AggFunc)]
    return list(dict.fromkeys(named))


_SUBTOTAL_FORMS = (exp.Rollup, exp.Cube, exp.GroupingSets)


def _subtotal_forms(group: exp.Group) -> list[exp.Expression]:
    """The ROLLUP, CUBE and GROUPING SETS nodes of a GROUP BY, found by node TYPE wherever the group
    keeps them. sqlglot 30.12 files them under the args `rollup`, `cube` and `grouping_sets`; 30.19
    puts the same nodes in `expressions`. Reading the arg names lost every subtotal form on 30.19
    (M121): node types are stable across versions in a way arg names are not."""
    found = []
    for value in group.args.values():
        for node in value if isinstance(value, list) else [value]:
            if isinstance(node, _SUBTOTAL_FORMS):
                found.append(node)
    return found


def _repeated(table: str, by: str, key: tuple[str, ...]) -> str:
    """Why `table`'s rows repeat: it meets `by` on `key`, which repeats in `by`."""
    return (f"each {table} row is repeated once per matching {by} row "
            f"({by}.{', '.join(key)} is not unique)")


def _inflated(aliases: list[str], sources: dict[str, str], dup, select: exp.Select,
              windowed: bool = False) -> Refusal:
    because, keys = [], {}
    for a in aliases:
        entered, key = dup[a]
        because.append(_repeated(sources[a], sources[entered], key))
        keys.update(dict.fromkeys(key))
    tables = " and ".join(dict.fromkeys(sources[a] for a in aliases))
    key = ", ".join(keys)
    head = ("This query aggregates across a join that multiplies rows, so the result is "
            f"inflated: {'; '.join(because)}.")
    if windowed:
        # A window keeps one output row per input row; the GROUP BY advice below would discard
        # its partition and that row-level grain.
        return Refusal(code=RefusalCode.FAN_OUT, message=(
            f"{head} Compute the window on {tables}'s own rows in a CTE or subquery, keeping its "
            "PARTITION BY, then join that result instead of the raw table."))
    # The first wording said "grouped by the key you join or group on", and the local 14B did
    # exactly that: a CTE per fact grouped by the join key, inner-joined on it, which drops every
    # key present in only one table and repaired 0 of 8. So name the ANSWER's grain instead, and
    # say how to combine without an inner join -- per region it drops a region, one grain up.
    grouped = _grouping(select)
    by_key = grouped is not None and any(
        g.split(".")[-1].lower() in {k.lower() for k in keys} for g in grouped)
    group = select.args.get("group")
    subtotals = group is not None and bool(_subtotal_forms(group))
    if grouped is None:
        grain = "reduced to one overall total with no GROUP BY"
        combine = "then CROSS JOIN those one-row totals"
    else:
        columns = ", ".join(grouped) or "the columns your query groups by"
        # NULL-safe, because GROUP BY puts NULL keys in one group and `=` never matches NULL to
        # NULL: a plain FULL OUTER JOIN returns a NULL group as two half-rows.
        on = (f"joining on {columns} with IS NOT DISTINCT FROM and outputting COALESCE of the two "
              "sides' values (an inner join, or plain =, drops a group present on one side only "
              "or whose value is NULL)")
        if subtotals:
            # Flattened to its columns, a ROLLUP loses its subtotal and grand-total rows; kept
            # whole, a subtotal row and a real NULL group are both NULL in the column, and only
            # GROUPING() tells them apart.
            grain = (f"grouped exactly as your query groups ({group.sql()}) with "
                     f"GROUPING({columns}) kept as a column")
            combine = f"then FULL OUTER JOIN those results on that GROUPING column too, {on}"
        else:
            grain = (f"grouped by the answer's own columns ({columns}), joining in only the lookup "
                     "table that supplies a column it lacks")
            combine = f"then FULL OUTER JOIN those per-group results, {on}"
    avoid = "" if by_key else f", not by the join key ({key})"
    warn = "" if by_key else (
        f" Grouping each table by {key} and inner-joining the results drops every "
        f"{' or '.join(keys)} value that appears in only one table.")
    # An inner join can MEAN "only keys in both" (products that had returns); whole-table totals
    # widen that cohort silently. Usually it is an accident -- the loss ratio's was -- so the
    # restriction is kept only when the question sets it.
    cohort = (" These totals count every key; only if the question itself limits the answer to "
              "keys present in both tables, restrict each table with EXISTS on the other first.")
    return Refusal(
        code=RefusalCode.FAN_OUT,
        message=(
            f"{head} Aggregate each of {tables} in its own CTE or subquery, {grain}{avoid}; "
            f"{combine}.{warn}{cohort}"
        ),
    )


def _counted_chasm(agg: exp.Expression, sources: dict[str, str]) -> Refusal:
    tables = ", ".join(dict.fromkeys(sources.values()))
    return Refusal(
        code=RefusalCode.FAN_OUT,
        message=(
            f"{agg.sql()} counts rows of a join in which every table is repeated ({tables}), so "
            "it counts combinations rather than rows of any one table. Count the table you mean "
            "on its own, or use COUNT(DISTINCT <that table's key>)."
        ),
    )

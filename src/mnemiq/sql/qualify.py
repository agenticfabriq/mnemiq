from __future__ import annotations

from sqlglot import exp

from mnemiq.sql.identifiers import resolve, resolve_exactly


def object_key(table: exp.Table) -> str:
    """The object-id form a table node maps to, and the ONE place that question is answered.

    A federated deployment shows the model 'catalog.table' (parsed as db=catalog); single-source
    shows a bare name (db unset). A bare name when db is unset keeps single-source byte-for-byte.

    Every qualifier the reference carries is included. Dropping the catalog made
    `other.public.entitlement` and `public.entitlement` the same key, so a policy filter could
    read a different catalog's table; snapshot object-ids never carry three parts, so a
    three-part reference now matches nothing and is refused.

    A quoted identifier containing a literal dot is ambiguous against a dotted key --
    `"pg.entitlement"` joins to the same string as `pg.entitlement`. It is left ambiguous here
    rather than made unmatchable: a discovered table genuinely named `sales.2026` has that
    string as its object-id, and refusing it would make a real table unqueryable. The grant
    check tells the two apart by their parts (`key_parts`, M226), deciding a reference against
    a held key only where it is written in that key's parts, three-part references included;
    row-filter validation refuses dotted identifiers itself.

    This was three functions (`object_key`, `_full_key`, and a bare `.name`) that disagreed,
    and every disagreement between them was a bypass.
    """
    return ".".join(p for p in (table.text("catalog"), table.text("db"), table.name) if p)


def engine_key(table: exp.Table, dialect: str | None) -> str | None:
    """The object id the ENGINE reads this reference as: each part resolved by the dialect's
    rules, quoting included, and joined as `object_key` joins them. None where a part is not a
    plain identifier, or holds a character the engine may fold another way (`resolve_exactly`),
    so nothing can be said about how it is read.

    `object_key` is the name as written, and every check looks a table up by it. The two agree
    only where the engine reads the name as written, which is `engine_key(t) == stored_key(
    object_key(t))`: on Oracle an unquoted `sales` is read as SALES, so a grant keyed by a quoted
    `sales` matched the written name while Oracle read another table (M223). The grant check
    decides a reference only where they agree (`authz_guard.not_read_as_written`).
    """
    parts = engine_parts(table, dialect)
    return None if parts is None else ".".join(parts)


def engine_parts(table: exp.Table, dialect: str | None) -> tuple[str, ...] | None:
    """`engine_key`'s parts, before the join: catalog, schema and name as the engine reads each,
    those present. None where any is not a plain identifier or not read exactly."""
    parts = []
    for arg in ("catalog", "db", "this"):
        part = table.args.get(arg)
        if part is None:
            continue
        read = (resolve_exactly(part.name, quoted=bool(part.quoted), dialect=dialect)
                if isinstance(part, exp.Identifier) else None)
        if read is None:
            return None
        if read:
            parts.append(read)
    return tuple(parts)


def key_parts(key: str, registry: dict[str, str] | None) -> tuple[str, ...]:
    """The parts a reference to the held `key` is written in, which the key's string cannot say
    (M226): `object_key` joins with dots, so a table stored as `aux.secret` and the reference
    `aux.secret`, table `secret` in schema `aux`, have one key. The deployment says it. A single
    source keys a table by its name alone, whatever the name holds; a federated one keys it as
    `catalog.table`, split after the catalog, which is one the registry names. No registry is a
    single source, as `decide` reads it."""
    if registry:
        catalog, dot, name = key.partition(".")
        if dot and name and catalog in registry:
            return (catalog, name)
    return (key,)


def stored_parts(key: str, registry: dict[str, str] | None, dialect: str | None) -> tuple[str, ...]:
    """`key_parts`, each read as `stored_key` reads a stored name: what `engine_parts` must equal
    for a reference to be read as that key."""
    return tuple(stored_key(part, dialect) for part in key_parts(key, registry))


def stored_key(key: str, dialect: str | None) -> str:
    """The name a stored object id is read as: itself where quoting keeps case (Postgres,
    Oracle: a catalog keeps `SALES` and `sales` apart), its fold where the engine folds every
    spelling (DuckDB, SQLite). What `engine_key` is compared with."""
    return resolve(key, quoted=True, dialect=dialect)


def expand_tables(ast: exp.Expression, registry: dict[str, str]) -> None:
    """Rewrite each 'catalog.table' node to the executable 'catalog.schema.table', in place.
    registry maps a catalog alias to its source schema. No-op when registry is empty (single
    source) -- so the single-source plan is unchanged. The catalog is the identifier as written,
    quotes kept."""
    if not registry:
        return
    for table in ast.find_all(exp.Table):
        db = table.text("db")
        if db in registry and not table.args.get("catalog"):
            table.set("catalog", table.args["db"].copy())
            table.set("db", exp.to_identifier(registry[db]))


def names_one_object(name: str, candidates, *, fold=str.lower) -> bool:
    """Whether `name` and any of `candidates` are the same object id, ignoring case.

    Used by `AccessPolicy.denies` / `.masks` / `.row_filter_for` and by `check_values`, which
    each carried their own copy of this rule until a review gate pointed out that adding a third
    was the M30 shape -- two implementations of a control diverging exactly where nobody was
    looking -- in a branch whose commit messages were about that shape.

    NOT yet every site. `views.py` still answers the same question independently, in `_spellings`
    and in two inline comparisons, because it widens a set of spellings in both directions rather
    than answering yes/no about one name. Left alone deliberately, and named here so the next
    reader knows it was considered rather than missed -- an earlier draft of this docstring
    claimed the consolidation was complete, and it is not.

    Case only. Unquoted identifiers are case-insensitive in all three engines; a QUOTED one is
    case-sensitive in Postgres, and nothing here can tell them apart because quoting is discarded
    before any caller reaches this. That is M55, and it is open -- when it is settled, this is the
    single function that has to learn about it.

    `fold` is how far case is ignored, and the direction of the comparison decides it. The default
    folds every letter, wider than DuckDB, SQLite and Postgres, which fold ASCII only; that only
    over-matches, which is safe where a match RESTRICTS -- a filter, a mask or a denial applied to
    more. Where a match GRANTS, over-matching vouches for an object the engine keeps apart, so
    `AccessPolicy.names` passes `identifiers.ascii_lower`: with the wide fold, a grant on `Ä` let a
    card name a join to an ungranted `ä` (M154).
    """
    folded = fold(name)
    return any(fold(c) == folded for c in candidates)

"""The locks a statement sent through DuckDB's PostgreSQL scanner is checked and run under, as the statements that take
them and the rule for which relations they are taken on.

A call takes ACCESS SHARE, the lock any read takes, on the relations its statement could read, on its own connection to
the source, before it reads what the check decides the statement by, and keeps it until it ends. So what the check read
of a table, a view and their columns holds until the statement has run: a change to one waits for the call, and a call
that comes while a change is under way waits for that and then reads the relation as the change left it.

The call's transaction on the source reads one snapshot, so the locks have to come before it, or what the snapshot shows
has to be compared with the source once they are held:

* `first_lock_statement`, sent before anything of the call has set the snapshot: `SET TRANSACTION NOT DEFERRABLE`, which
  changes nothing and which PostgreSQL refuses once a snapshot is set, then `LOCK TABLE`, which sets none. Both going
  through shows that the snapshot, set by whatever is read next, is no older than the locks.
* `later_lock_statement`, where the snapshot came first: on a later statement of a string, where DuckDB read the
  source's catalogue in the call, and wherever a relation is locked by naming it in a `PREPARE`, which sets the
  snapshot. LOCK TABLE asks SELECT on the whole table, and takes no materialized view or foreign table; PostgreSQL takes
  the same lock as it parses a statement, asking nothing but USAGE on the schema and planning nothing. The facts read
  then can be older than the locks, and `comparison_statement` compares what they rest on with the source as it is under
  them.

Every name the statements here write is a quoted one with its schema, and every function, operator and type of theirs is
named with `pg_catalog`. Nothing here touches DuckDB: `mnemiq.adapters.call_locks` sends the statements.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from mnemiq.adapters.pg_keys import EQ, NE, oid_constant, pg_catalog_operator, quoted
from mnemiq.sql.quoting import identifier

# How long a call waits at a time for a lock another session holds or waits for, in milliseconds. It then gives back
# every lock it holds and asks again, so it never holds one table while it waits long for another; and a connection
# DuckDB reads a part of a table on, which finds a change waiting for the call itself, waits no longer.
ROUND_MS = 500

# The setting that has a connection give up on a lock, as `current_setting` writes its value, and the one naming the
# language the source writes its messages in.
LOCK_TIMEOUT = ("SELECT pg_catalog.current_setting('lock_timeout') AS lock_timeout, "
                "pg_catalog.current_setting('lc_messages') AS lc_messages")
_UNITS_MS = {"": 1, "ms": 1, "s": 1000, "min": 60_000, "h": 3_600_000, "d": 86_400_000}
# Sent before the first lock, it is refused by a transaction that has a snapshot, and changes nothing in another.
NO_SNAPSHOT_YET = "SET TRANSACTION NOT DEFERRABLE"
_PREPARED = "mnemiq_lock"
# The first oid PostgreSQL gives an object made after the cluster (FirstNormalObjectId).
_FIRST_LATER_OID = 16384
_AT_LEAST, _JOINED = pg_catalog_operator(">="), pg_catalog_operator("||")
_PG_CLASS, _PG_REWRITE = 1259, 2618  # the catalogues of relations and of rules, by oid
# The kinds of relation DuckDB's scanner reads that hold rows of their own, and those that hold none.
_STORED, _FOREIGN = "rm", "f"
_VIEW = "v"
_PARTITIONED = "p"


def messages_in_english(lc_messages: str) -> bool:
    """Whether a source with this `lc_messages` writes its messages in English for certain: `C`, `POSIX` and any locale
    of English. An empty one, which takes the server's environment's, is not certain."""
    return re.match(r"(?:c|posix)(?:[.@]|$)|en", lc_messages, re.IGNORECASE) is not None


def lock_timeout_ms(setting: str) -> int | None:
    """The `lock_timeout` PostgreSQL gives as `setting` (`500ms`, `2s`, `0` for none), in milliseconds; None for one
    that is not written so."""
    found = re.fullmatch(r"(\d+)(ms|s|min|h|d)?", setting.strip())
    return int(found[1]) * _UNITS_MS[found[2] or ""] if found else None


def lock_timeout_statement(milliseconds: int | None) -> str:
    """The statement that has the transaction's later statements wait for a lock `milliseconds` at most, 0 for as long
    as they may run, and None for as long as the connection began with."""
    return "SET LOCAL lock_timeout " + ("TO DEFAULT" if milliseconds is None else f"= {int(milliseconds)}")


@dataclass(frozen=True)
class Relation:
    """What the source says of a relation a scan could read: its `oid`; its `kind` (`pg_class.relkind`); whether the
    connecting role `may_select` from the whole of it, and `may_use` its schema; and whether others inherit from it, or
    did (`has_children`), and whether it has rules, or had (`has_rules`)."""

    oid: int
    kind: str
    may_select: bool
    may_use: bool
    has_children: bool
    has_rules: bool = False

    @property
    def by_lock_table(self) -> bool:
        """Whether LOCK TABLE takes it for the role whatever else holds: a table it may read whole. A view is locked by
        a parse once the snapshot is set, since LOCK TABLE asks SELECT on the whole of each table under it, of the
        view's owner."""
        return self.kind in "rp" and self.may_select

    @property
    def by_first_lock(self) -> bool:
        """Whether LOCK TABLE can be expected to take it (`first_lock_statement`): as `by_lock_table`, or a view."""
        return self.kind in "rpv" and self.may_select


Name = tuple[str, str]  # a relation's schema and name


def folded(name: str) -> str:
    """`name` as DuckDB compares names: whatever the case of a letter from A to Z, and of no other."""
    return name.encode().lower().decode()


def relation_name(name: Name) -> str:
    """The relation `name` as a statement on the source names it: each part quoted."""
    return ".".join(identifier(part, "postgres") for part in name)


def _lock_table(names: Iterable[Name]) -> str:
    return f"LOCK TABLE {', '.join(relation_name(name) for name in names)} IN ACCESS SHARE MODE"


def _between(statements: Sequence[str], round_ms: int | None, own_ms: int | None) -> list[str]:
    """`statements` run waiting for a lock `round_ms` at most, the connection's own `own_ms` given back after; or, with
    no `round_ms`, waiting as the connection does."""
    if round_ms is None:
        return list(statements)
    return [lock_timeout_statement(round_ms), *statements, lock_timeout_statement(own_ms)]


def first_lock_statement(names: Collection[Name], round_ms: int, own_ms: int | None) -> str:
    """The one string that locks `names` before the transaction has a snapshot, and fails where it has one: LOCK TABLE
    of each, which takes a partitioned table's partitions, a parent's children and what a view reads with it, waiting
    for each `round_ms` at most, the connection's own `own_ms` given back after."""
    return "; ".join([NO_SNAPSHOT_YET, *_between([_lock_table(sorted(names))], round_ms, own_ms)])


def later_lock_statement(relations: Mapping[Name, Relation], round_ms: int | None, own_ms: int | None) -> str:
    """The one string that locks `relations` whatever snapshot the transaction has, each as `Relation.by_lock_table`
    says; and, where one is locked by a parse, which takes what a view reads with it and no partition of any, every
    partition of the partitioned tables among them and beneath them (`_beneath`), by `pg_partition_tree`, which asks
    nothing on them or their schema."""
    whole = [name for name in sorted(relations) if relations[name].by_lock_table]
    parsed = [name for name in sorted(relations) if name not in whole]
    statements = [_lock_table(whole)] if whole else []
    if parsed:
        statements += [*_parsed(parsed), (
            f"WITH RECURSIVE {_beneath([relations[name].oid for name in parsed])} "
            "SELECT pg_catalog.count(*) FROM beneath AS b "
            f"JOIN pg_catalog.pg_class AS c ON c.oid {EQ} b.oid "
            "CROSS JOIN LATERAL pg_catalog.pg_partition_tree(CAST(b.oid AS pg_catalog.regclass)) AS t "
            f"WHERE c.relkind {EQ} '{_PARTITIONED}'")]
    return "; ".join(_between(statements, round_ms, own_ms))


def children_lock_statement(children: Collection[Name], round_ms: int | None, own_ms: int | None) -> str:
    """The one string that locks `children`, tables inheriting from one the transaction holds (`children_statement`)."""
    return "; ".join(_between(_parsed(sorted(children)), round_ms, own_ms))


def _parsed(names: Iterable[Name]) -> list[str]:
    named = ", ".join(f"ONLY {relation_name(name)}" for name in names)
    return [f"PREPARE {_PREPARED} AS SELECT 1 FROM {named}", f"DEALLOCATE {_PREPARED}"]


def _kinds(column: str, kinds: str) -> str:
    return "(" + " OR ".join(f"{column} {EQ} '{kind}'" for kind in kinds) + ")"


_OF_ROWS = _kinds("c.relkind", _STORED + _VIEW + _FOREIGN + _PARTITIONED)
# The relations of rows `beneath` that are not `locked`, PostgreSQL's own left out, for a FROM clause: an index, of
# whose partitions' a partitioned one has as many, and a sequence a view names, are none.
_NOT_HELD = (f"beneath AS b JOIN pg_catalog.pg_class AS c ON c.oid {EQ} b.oid AND {_OF_ROWS} "
             f"AND c.oid {_AT_LEAST} {oid_constant(_FIRST_LATER_OID)} "
             f"AND NOT EXISTS (SELECT 1 FROM locked AS l WHERE l.oid {EQ} b.oid)")


def _union(oids: Iterable[int]) -> str:
    return "".join(f" UNION SELECT {oid_constant(oid)}" for oid in sorted(set(oids)))


def _beneath(named: Iterable[int], also: str = "") -> str:
    """The common table expression `beneath`(oid): the relations `named`, by oid, and those `also` selects, with every
    one that a view among them reads and every one that inherits from one of them, however far down, as the
    transaction's snapshot has them. What a view reads is what its definition depends on."""
    return (f"beneath(oid) AS ((SELECT CAST(0 AS pg_catalog.oid) WHERE FALSE{_union(named)}{also}) UNION SELECT n.oid "
            "FROM beneath AS b CROSS JOIN LATERAL ("
            f"SELECT i.inhrelid FROM pg_catalog.pg_inherits AS i WHERE i.inhparent {EQ} b.oid UNION ALL "
            "SELECT d.refobjid FROM pg_catalog.pg_class AS v "
            f"JOIN pg_catalog.pg_rewrite AS r ON r.ev_class {EQ} v.oid AND r.ev_type {EQ} '1' "
            f"JOIN pg_catalog.pg_depend AS d ON d.classid {EQ} {oid_constant(_PG_REWRITE)} AND d.objid {EQ} r.oid "
            f"AND d.refclassid {EQ} {oid_constant(_PG_CLASS)} "
            f"WHERE v.oid {EQ} b.oid AND v.relkind {EQ} '{_VIEW}') AS n(oid))")


def _held_and_beneath(named: Iterable[int], apart: Iterable[int], only_these: bool) -> str:
    """The common table expressions `locked`(oid), the relations of rows the transaction holds, and any its snapshot
    does not have, PostgreSQL's own left out and those `apart`, children nothing the role may do locks, counted as held;
    and `beneath` (`_beneath`) of the relations `named`, and, where the transaction holds `only_these`, what the call locked
    for its statement, of every one it holds: a string's statement before has PostgreSQL lock what it writes too, and
    what a foreign key of that is checked against, which no read is of."""
    held = (f"SELECT DISTINCT k.relation FROM pg_catalog.pg_locks AS k WHERE k.pid {EQ} pg_catalog.pg_backend_pid() "
            f"AND k.locktype {EQ} CAST('relation' AS pg_catalog.text) AND k.granted "
            f"AND k.relation {_AT_LEAST} {oid_constant(_FIRST_LATER_OID)}")
    return (f"locked(oid) AS MATERIALIZED (SELECT l.relation FROM ({held}{_union(apart)}) AS l "
            f"LEFT JOIN pg_catalog.pg_class AS c ON c.oid {EQ} l.relation "
            f"WHERE c.oid IS NULL OR {_OF_ROWS}), {_beneath(named, ' UNION SELECT oid FROM locked' if only_these else '')}")


def children_statement(named: Iterable[int], apart: Iterable[int], only_these: bool) -> str:
    """The statement listing every relation beneath those `named`, by oid (`_held_and_beneath`), that the transaction
    does not hold, those `apart` left out: its schema, its name, its oid, and whether the role may use its schema."""
    return (f"WITH RECURSIVE {_held_and_beneath(named, apart, only_these)} "
            "SELECT CAST(n.nspname AS pg_catalog.text) AS schema_name, "
            "CAST(c.relname AS pg_catalog.text) AS table_name, CAST(c.oid AS pg_catalog.int8) AS table_oid, "
            "pg_catalog.has_schema_privilege(n.oid, 'USAGE') AS may_use "
            f"FROM {_NOT_HELD} JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace")


def _text(text: str) -> str:
    """`text` as a statement writes it as a value of type text: a literal, or, where it holds a backslash, which none
    may (`pg_keys.quoted`), or a dollar sign, of which the string a statement is sent in ends with two
    (`pg_scanner._postgres_query`), literals joined by the character."""
    return "(" + f" {_JOINED} ".join(
        f"pg_catalog.chr({ord(part)})" if part in ("\\", "$") else f"CAST({quoted(part)} AS pg_catalog.text)"
        for part in re.split(r"([\\$])", text)) + ")"


def relations_statement(tables: Sequence[str], kinds: str) -> str:
    """The statement listing every relation, in any schema, whose name is one of `tables`, and whose kind is one of
    `kinds` (`pg_projection`'s): its schema, its name and what `Relation` holds; or, where one of `tables` holds a line
    break, any name holding one, as `pg_projection.column_facts_statement` does. Sent where the statement reads no
    column of any table, and that statement, which lists the same, is not."""
    return (f"SELECT CAST(ns.nspname AS pg_catalog.text) AS schema_name, CAST(c.relname AS pg_catalog.text) AS "
            f"table_name, {', '.join(f'{expression} AS {name}' for name, expression in RELATION_FACTS)} "
            f"FROM pg_catalog.pg_class AS c JOIN pg_catalog.pg_namespace AS ns ON ns.oid {EQ} c.relnamespace "
            f"WHERE ({_of_a_name(tables)}) AND {kinds}")


def _of_a_name(tables: Sequence[str]) -> str:
    """Whether `pg_class`, as `c`, has a relation of one of `tables`' names, as `relations_statement` matches them."""
    named = " OR ".join(f"c.relname {EQ} CAST({quoted(table)} AS pg_catalog.name)" if "\\" not in table else
                        f"CAST(c.relname AS pg_catalog.text) {EQ} {_text(table)}" for table in tables)
    if any("\n" in table for table in tables):
        named += (f" OR pg_catalog.strpos(CAST(c.relname AS pg_catalog.text), pg_catalog.chr(10)) "
                  f"{pg_catalog_operator('>')} 0")
    return named


# A name of the source's as `folded` gives it: by the rules of the collation C, no other letter has another case.
_FOLDED = 'pg_catalog.lower(CAST({} AS pg_catalog.text) COLLATE pg_catalog."C")'


def called_statement(names: Iterable[str], kinds: str) -> str:
    """The statement listing what the source has under any of `names`, folded (`folded`), PostgreSQL's own left out: each
    relation of one of `kinds` (`pg_projection`'s), as `relation`, each enum and each composite that is no table's, as
    `type`, and each schema, as `schema`: which it is, its schema and its name."""
    listed = f"(ARRAY[{', '.join(map(_text, sorted(names)))}])"
    of = {name: f"{_FOLDED.format(name)} {EQ} ANY {listed}" for name in ("c.relname", "t.typname", "n.nspname")}
    own = f"n.nspname {NE} 'pg_catalog' AND n.nspname {NE} 'information_schema'"
    text = "CAST({} AS pg_catalog.text)".format
    return (f"SELECT {text(quoted('relation'))} AS what, {text('n.nspname')} AS schema_name, "
            f"{text('c.relname')} AS name FROM pg_catalog.pg_class AS c "
            f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace "
            f"WHERE {own} AND {kinds} AND {of['c.relname']} UNION ALL "
            f"SELECT 'type', {text('n.nspname')}, {text('t.typname')} FROM pg_catalog.pg_type AS t "
            f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} t.typnamespace "
            f"WHERE {own} AND {of['t.typname']} AND (t.typtype {EQ} 'e' OR EXISTS (SELECT 1 FROM pg_catalog.pg_class AS c "
            f"WHERE c.oid {EQ} t.typrelid AND c.relkind {EQ} 'c')) UNION ALL "
            f"SELECT 'schema', {text('n.nspname')}, '' FROM pg_catalog.pg_namespace AS n "
            f"WHERE {own} AND {of['n.nspname']}")


def keys_statement(tables: Iterable[Name]) -> str:
    """The statement listing the columns of each primary key and each unique constraint of `tables`, in the key's order:
    the table's schema and its name, the key's name, whether it is the primary one, and the column."""
    named = " OR ".join(f"(c.relname {EQ} CAST({_text(table)} AS pg_catalog.name) AND "
                        f"n.nspname {EQ} CAST({_text(schema)} AS pg_catalog.name))" for schema, table in sorted(tables))
    return ("SELECT CAST(n.nspname AS pg_catalog.text) AS schema_name, CAST(c.relname AS pg_catalog.text) AS table_name, "
            f"CAST(k.conname AS pg_catalog.text) AS key_name, k.contype {EQ} 'p' AS is_primary, "
            "CAST(a.attname AS pg_catalog.text) AS column_name FROM pg_catalog.pg_constraint AS k "
            f"JOIN pg_catalog.pg_class AS c ON c.oid {EQ} k.conrelid "
            f"JOIN pg_catalog.pg_namespace AS n ON n.oid {EQ} c.relnamespace "
            "CROSS JOIN LATERAL pg_catalog.generate_subscripts(k.conkey, 1) AS p(place) "
            f"JOIN pg_catalog.pg_attribute AS a ON a.attrelid {EQ} k.conrelid AND a.attnum {EQ} k.conkey[p.place] "
            f"WHERE (k.contype {EQ} 'p' OR k.contype {EQ} 'u') AND ({named}) ORDER BY c.oid, k.conname, p.place")


def versions_statement(tables: Sequence[str]) -> str:
    """The statement listing the version of every row the source's catalogue has of a relation whose name is one of
    `tables`, and of its columns: the relation's oid, the transaction that wrote its row and its schema's (`xmin`), and,
    for each of its columns, the number and the transaction that wrote that one's. Any change made to one of them since
    writes a row anew, so two readings that are the same have none between them, a change taken back included."""
    return (f"SELECT CAST(c.oid AS pg_catalog.text) AS relation, CAST(c.xmin AS pg_catalog.text) AS written, "
            f"CAST(ns.xmin AS pg_catalog.text) AS schema_written, CAST(a.attnum AS pg_catalog.text) AS number, "
            f"CAST(a.xmin AS pg_catalog.text) AS column_written FROM pg_catalog.pg_class AS c JOIN "
            f"pg_catalog.pg_namespace AS ns ON ns.oid {EQ} c.relnamespace LEFT JOIN pg_catalog.pg_attribute AS a ON "
            f"a.attrelid {EQ} c.oid WHERE {_of_a_name(tables)}")


# What `Relation` holds, as a statement over `pg_class` as `c` and `pg_namespace` as `ns` reads it, by column. The two
# privileges are asked of functions, which answer by the source as it is, not as the snapshot has it.
RELATION_FACTS = (
    ("table_oid", "CAST(c.oid AS pg_catalog.int8)"),
    ("table_kind", "CAST(c.relkind AS pg_catalog.text)"),
    ("may_select", "pg_catalog.has_table_privilege(c.oid, 'SELECT')"),
    ("may_use", "pg_catalog.has_schema_privilege(ns.oid, 'USAGE')"),
    ("has_children", "c.relhassubclass"),
    ("has_rules", "c.relhasrules"),
)


# How many numerics' digits one comparison asks for: two columns of its answer each, of the 1,664 PostgreSQL lets it have.
DIGITS_AT_ONCE = 800


def comparison_statement(named: Mapping[Name, Relation], columns: Mapping[tuple[str, str, str], int],
                         apart: Collection[int] = (), only_these: bool = True,
                         digits: Mapping[tuple[str, str, str], str] = MappingProxyType({})) -> str:
    """The statement comparing what the facts rest on, which can be older than the call's locks, with the source as it
    is under them, in one row (`unchanged` reads the first five of its columns):

    * `names`: whether each of `named`, the relations locked under a name a scan reads, is still the relation of that
      name;
    * `types`: whether each of `columns` (by schema, table and column) still has the type the facts give, by its oid,
      read of a null of the table's row type, which reads no table;
    * `held`: how many relations a scan could read the transaction holds, `named`, the tables under a view and a
      parent's children among them, with those `apart`, children nothing the role may do locks, by oid; and `same`: how
      many of them hold the rows the snapshot reads of them: the file a relation's rows are in is the one the snapshot
      has (`pg_relation_filenode`), or it is of a kind that has none by the source as it is. PostgreSQL's own relations
      are left out: only it rewrites them, and keeps their rows visible;
    * `uncovered`: how many it does not hold of what stands beneath `named`, and beneath every relation it holds where
      it holds `only_these`, what the call locked for its statement (`_held_and_beneath`);
    * for each of `digits`, numeric columns, `DIGITS_AT_ONCE` of them at most, by the type the facts give, its digits
      with it: a null of the column, and one of that type (`now_0` and `was_0`, ..). PostgreSQL has no function that
      gives a column's digits by the source as it is, and tells them with an answer's columns.

    The functions here read PostgreSQL's caches of its catalogue, which are the source as it is; the tables they are
    compared with are read by the snapshot."""
    def every(conditions: list[str]) -> str:
        return " AND ".join(conditions) or "TRUE"

    names = every([f"CAST(pg_catalog.to_regclass({_text(relation_name(name))}) AS pg_catalog.oid) {EQ} "
                   f"{oid_constant(named[name].oid)}" for name in sorted(named)])
    types = every([
        f"CAST(pg_catalog.pg_typeof({_field(*column)}) AS pg_catalog.oid) {EQ} {oid_constant(columns[column])}"
        for column in sorted(columns)])
    kind = f"(pg_catalog.pg_identify_object({oid_constant(_PG_CLASS)}, h.oid, 0)).type"
    return (
        f"WITH RECURSIVE {_held_and_beneath([relation.oid for relation in named.values()], apart, only_these)}, "
        "held(oid, kind, file, now) AS MATERIALIZED (SELECT l.oid, c.relkind, c.relfilenode, "
        "pg_catalog.pg_relation_filenode(l.oid) FROM locked AS l "
        f"LEFT JOIN pg_catalog.pg_class AS c ON c.oid {EQ} l.oid) "
        f"SELECT ({names}) AS names, ({types}) AS types, "
        "(SELECT pg_catalog.count(*) FROM held) AS held, "
        "(SELECT pg_catalog.count(*) FROM held AS h WHERE CASE "
        f"WHEN {_kinds('h.kind', _STORED)} THEN h.file {NE} {oid_constant(0)} AND h.now {EQ} h.file "
        f"WHEN {_kinds('h.kind', _VIEW)} THEN h.now IS NULL AND {kind} {EQ} CAST('view' AS pg_catalog.text) "
        f"WHEN {_kinds('h.kind', _FOREIGN)} THEN h.now IS NULL AND {kind} {EQ} CAST('foreign table' AS "
        "pg_catalog.text) "
        f"WHEN {_kinds('h.kind', _PARTITIONED)} THEN h.now IS NULL AND pg_catalog.pg_get_partkeydef(h.oid) IS NOT NULL "
        "ELSE FALSE END) AS same, "
        f"(SELECT pg_catalog.count(*) FROM {_NOT_HELD}) AS uncovered" + "".join(
            f", {_field(*column)} AS now_{i}, CAST(NULL AS {digits[column]}) AS was_{i}"
            for i, column in enumerate(sorted(digits))))


def _field(schema: str, table: str, column: str) -> str:
    """The field called as the column, of a null of the table's row type."""
    return f"(CAST(NULL AS {relation_name((schema, table))})).{relation_name((column,))}"


def unchanged(rows: Sequence[tuple], named: Mapping[Name, Relation]) -> bool:
    """Whether `comparison_statement`'s answer for `named` shows nothing changed. Any other answer is a change: no row
    or several, a comparison that came out null, and one covering fewer relations than the transaction holds or than it
    was asked of."""
    if len(rows) != 1 or len(rows[0]) != 5:
        return False
    names, types, held, same, uncovered = rows[0]
    later = sum(relation.oid >= _FIRST_LATER_OID for relation in named.values())
    return (names is True and types is True and held is not None and held == same and uncovered == 0
            and held >= later)


# DuckDB's functions that take a query, or a table's name, as a string and read it, and its own macros over one of them
# (DuckDB 1.5.4): what they read need not show in the statement's names, and can be worked out as it is planned.
READS_BY_STRING = frozenset({"query", "query_table", "json_execute_serialized_sql", "histogram", "histogram_values"})


@dataclass(frozen=True)
class Naming:
    """What a statement's text shows of the relations it reads, for the choice of those it is locked on (`could_read`).

    `text`: the statement, folded; `words`: the names in it, quotes taken off and folded; `joined`: each
    two of them joined by a dot, which show the adapter a relation of DuckDB's record the source no longer has;
    `lookup`: the catalog and the schema a name written with neither is looked up in; `hidden`: whether what the
    statement reads need not show in its text at all: a statement of a kind other than a read or a write of rows, one
    after another of its string, and one calling a function that takes a query or a table's name as a string
    (`READS_BY_STRING`).

    A mistake here costs the call one more round: what it leaves unlocked is `mnemiq.adapters.call_locks` to find, by
    another way, before the statement is sent."""

    text: str
    words: frozenset[str]
    joined: frozenset[tuple[str, str]]
    lookup: tuple[str, str]
    hidden: bool

    def _stands(self, name: str) -> bool:
        return folded(name.replace('"', '""')) in self.text

    def could_read(self, catalog: str, name: Name, one_catalog: bool) -> bool:
        """Whether a scan of a relation called as `name` is could be of the one in `catalog` and `name`'s schema. In
        doubt it could: every relation of the name where the text cannot be trusted to show which (`hidden`, or the name
        not standing in it as a name); otherwise one of a catalog whose name stands anywhere in the text, or of the only
        PostgreSQL one a scan could be of (`one_catalog`), that is in the schema a bare name is looked up in, in
        `public`, where a table named with its catalog alone is, or in a schema whose name stands anywhere in the
        text."""
        schema, table = name
        if self.hidden or folded(table) not in self.words:
            return True
        # DuckDB finds a catalog and a schema whatever the case of their letters, and the one a source is configured
        # with is written as its manifest has it: of two schemas that differ in case alone, either could be meant.
        of, lookup = (folded(catalog), folded(schema)), tuple(map(folded, self.lookup))
        if not (one_catalog or of[0] == lookup[0] or self._stands(catalog)):
            return False
        return of[1] == "public" or of == lookup or self._stands(schema)

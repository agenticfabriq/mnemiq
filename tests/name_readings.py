"""Statements that read a bare name `k` which no FROM nearer than a SELECT has, where that SELECT has an output alias
`k` (or, for a derived row, a derived source called `k`) and the outermost query's table `o` has a column `k`: one for
each clause the name can sit in, at the SELECT itself (level 0) and in a query inside it (level 1 and 2), with and
without a FROM of its own. Each is run three ways, as written, with the alias renamed and with the name written `o.k`,
and the engine's reading of it told apart (`reading`): the alias (or the row), the enclosing column, the same either
way, or an error. Read by the tests that hold the guard's tables to what each engine reads.

Each statement reads `t` and `u` as tables, and again through derived tables that name their columns
(`over="derived"`), which no column a table gains reaches.

Tables: `o(id, k)` holding (1, 100), or another `k` (`outer`), or none; `t(id, v)` holding (1, 1), (2, 2), (3, 3);
`u(id, w)` holding (1, 10). Where a nearer table has gained a column `k` since the snapshot (`gain`), `t.k` holds 555
and `u.k` 777."""
from __future__ import annotations

import re
from dataclasses import dataclass

WRAP = "SELECT (SELECT {agg} FROM ({inner}) d) AS x FROM o"

# Where the name sits in the SELECT that has the alias: {R} is the name, or the query that reads it.
CLAUSES = {
    "select": ("max(z)", "SELECT v AS k, {R} + 1 AS z FROM t"),
    "select, in an aggregate": ("max(z)", "SELECT 2 AS k, sum(v * {R}) AS z FROM t"),
    "where": ("count(*)", "SELECT v AS k FROM t WHERE {R} > 1"),
    "group by": ("count(*)", "SELECT 2 AS k, count(*) AS n FROM t GROUP BY MOD(v, {R})"),
    "having": ("count(*)", "SELECT v AS k FROM t GROUP BY v HAVING {R} > 1"),
    "having, in an aggregate": ("count(*)", "SELECT v AS k FROM t GROUP BY v HAVING max({R}) > 1"),
    "qualify": ("count(*)", "SELECT v AS k FROM t QUALIFY row_number() OVER () > 0 AND {R} > 1"),
    "order by": ("max(id)", "SELECT id, -v AS k FROM t ORDER BY {R} + 0, id LIMIT 1"),
    "window": ("max(z)", "SELECT v AS k, sum(v) OVER (PARTITION BY {R} + 0) AS z FROM t"),
    "join on": ("count(*)", "SELECT t.v AS k FROM t JOIN t t2 ON {R} = t2.v"),
    "distinct on": ("count(*)", "SELECT DISTINCT ON ({R} + 0) MOD(v, 2) AS k FROM t"),
    "lateral": ("max(z)", "SELECT v AS k, l.z FROM t CROSS JOIN LATERAL (SELECT {R} + 0 AS z{F}) l"),
}
# Bare items, at the SELECT itself only.
BARE = {
    "group by, bare": ("count(*)", "SELECT MOD(v, 2) AS k FROM t GROUP BY {R}"),
    "order by, bare": ("max(id)", "SELECT id, -v AS k FROM t ORDER BY {R}, id LIMIT 1"),
    "distinct on, bare": ("count(*)", "SELECT DISTINCT ON ({R}) MOD(v, 2) AS k FROM t"),
}
# How the name is read from a clause: itself (level 0), or a query in the clause (level 1, 2).
SHAPES = {
    "itself": "@N",
    "a query with no FROM": "(SELECT @N + 0{DUAL})",
    "a query with a FROM": "(SELECT @N + u.w * 0 FROM u WHERE u.id = 1)",
    "an aggregate of a query with no FROM": "(SELECT max(@N + 0){DUAL})",
    "an aggregate of a query with a FROM": "(SELECT max(@N + u.w * 0) FROM u WHERE u.id = 1)",
    "a query in a query": "(SELECT (SELECT @N + u2.w * 0 FROM u u2 WHERE u2.id = 1) FROM u WHERE u.id = 1)",
    "a derived table in a query": "(SELECT max(q.z) FROM (SELECT @N + 0 AS z FROM u) q)",
}
# A derived source called `k`, whose row DuckDB reads by the name.
ROWS = {
    "the row, itself": "SELECT (SELECT CAST(@N AS VARCHAR) FROM (SELECT 7 AS a) k) AS x FROM o",
    "the row, a query with no FROM": "SELECT (SELECT (SELECT CAST(@N AS VARCHAR)) FROM (SELECT 7 AS a) k) AS x FROM o",
    "the row, a query with a FROM": "SELECT (SELECT (SELECT CAST(@N AS VARCHAR) FROM u WHERE u.id = 1) "
                                    "FROM (SELECT 7 AS a) k) AS x FROM o",
    "the row, a derived table beside it": "SELECT (SELECT max(z.x) FROM (SELECT 7 AS a) k, (SELECT CAST(@N AS VARCHAR) "
                                          "AS x) z) AS x FROM o",
}


@dataclass(frozen=True)
class Cell:
    clause: str
    shape: str
    template: str  # with the shape put in, `@N` the name, `k` the alias
    row: bool = False
    over: str = "tables"

    @property
    def level(self) -> int:
        return {"itself": 0, "a query with no FROM": 1, "a query with a FROM": 1, "an aggregate of a query with no FROM": 1,
                "an aggregate of a query with a FROM": 1, "a query in a query": 2,
                "a derived table in a query": 2}.get(self.shape, 0)


def cells() -> list[Cell]:
    out = []
    for clause, (agg, inner) in {**CLAUSES, **BARE}.items():
        shapes = ["itself"] if clause in BARE else list(SHAPES)
        for shape in shapes:
            if clause == "lateral":
                if shape not in ("a query with no FROM", "a query with a FROM"):
                    continue
                body = inner.replace("{R}", "@N").replace("{F}", "{DUAL}" if shape == "a query with no FROM"
                                                         else " FROM u WHERE u.id = 1")
                out.append(Cell(clause, shape, WRAP.format(agg=agg, inner=body)))
                continue
            out.append(Cell(clause, shape, WRAP.format(agg=agg, inner=inner.replace("{R}", SHAPES[shape]))))
    out += [Cell(name, name, sql, row=True) for name, sql in ROWS.items()]
    return out + [Cell(cell.clause, cell.shape, _over_derived(cell.template), cell.row, "derived") for cell in out]


def _over_derived(template: str) -> str:
    """`template` reading `t` and `u` through derived tables that name their columns."""
    sql = template.replace("FROM t JOIN t t2", "FROM <T> t JOIN <T> t2").replace("FROM u u2", "FROM <U> u2")
    sql = re.sub(r"FROM t\b", "FROM <T> t", sql)
    sql = re.sub(r"FROM u\b", "FROM <U> u", sql)
    return sql.replace("<T>", "(SELECT id, v FROM t)").replace("<U>", "(SELECT id, w FROM u)")


def render(cell: Cell, engine: str, reference: str = "k") -> str:
    """The cell's statement for `engine`, its name written as `reference` (`kk` renames the alias or row too)."""
    sql = cell.template
    if reference == "kk":
        sql = re.sub(r"\bAS k\b", "AS kk", sql) if not cell.row else re.sub(r"\) k\b", ") kk", sql)
    sql = sql.replace("@N", reference)
    if engine == "oracle":
        sql = sql.replace("{DUAL}", " FROM dual").replace(" LIMIT 1", " FETCH FIRST 1 ROWS ONLY")
        sql = sql.replace("AS VARCHAR)", "AS VARCHAR2(40))").replace("(SELECT 7 AS a)", "(SELECT 7 AS a FROM dual)")
        sql = re.sub(r"\(SELECT CAST\((\w+(?:\.\w+)?) AS VARCHAR2\(40\)\)\)", r"(SELECT CAST(\1 AS VARCHAR2(40)) FROM dual)",
                     sql)
        sql = sql.replace("(SELECT CAST(kk AS VARCHAR2(40)) AS x)", "(SELECT CAST(kk AS VARCHAR2(40)) AS x FROM dual)")
        sql = re.sub(r"\(SELECT CAST\(([\w.]+) AS VARCHAR2\(40\)\) AS x\)", r"(SELECT CAST(\1 AS VARCHAR2(40)) AS x FROM dual)",
                     sql)
    else:
        sql = sql.replace("{DUAL}", "")
    if engine == "sqlite":
        sql = re.sub(r"MOD\(v, ([^()]*(?:\([^()]*\))?[^()]*)\)", r"(v % \1)", sql)
    return sql


def supported(cell: Cell, engine: str) -> bool:
    """Whether the engine has the clause at all (a syntax error otherwise, which reads nothing)."""
    if engine == "sqlite" and (cell.clause in ("qualify", "lateral") or cell.clause.startswith("distinct on")):
        return False
    if engine == "postgres" and cell.clause == "qualify":
        return False
    if engine == "oracle" and cell.clause.startswith("distinct on"):
        return False
    return True


def setup(engine: str, gain: str | None = None, outer: int | None = 100) -> list[str]:
    """The tables, and where `gain` names `t` or `u`, that table with a column `k` the snapshot does not list; `o.k`
    holding `outer`, or no `o.k` where it is None."""
    statements = (["CREATE TABLE o (id INT, k INT)", f"INSERT INTO o VALUES (1, {outer})"] if outer is not None
                  else ["CREATE TABLE o (id INT)", "INSERT INTO o VALUES (1)"])
    statements += ["CREATE TABLE t (id INT, v INT" + (", k INT)" if gain == "t" else ")")]
    statements += [f"INSERT INTO t VALUES ({i}, {i}" + (", 555)" if gain == "t" else ")") for i in (1, 2, 3)]
    statements += ["CREATE TABLE u (id INT, w INT" + (", k INT)" if gain == "u" else ")"),
                   "INSERT INTO u VALUES (1, 10" + (", 777)" if gain == "u" else ")")]
    return statements


def reading(run, cell: Cell, engine: str, gained: str | None = None) -> str:
    """`alias` (the alias, or the row), `outer` (o.k), `same` (both alike), `error` or `?`: what the engine reads;
    where `gained` names the table that gained `k`, `gained` too, for that table's column."""
    written, renamed, outer = (run(render(cell, engine, reference)) for reference in ("k", "kk", "o.k"))
    if isinstance(written, Exception):
        return "error"
    if gained is not None:
        taken = run(render(cell, engine, f"{gained}.k"))
        if written == taken and written != renamed:
            return "gained"
    if written == renamed and written != outer:
        return "alias"
    if written == outer and written != renamed:
        return "outer"
    if written == renamed == outer:
        return "same"
    return "?"


SCHEMA = {"o": {"id", "k"}, "t": {"id", "v"}, "u": {"id", "w"}}


# Statements that read `k` through a written qualifier, `d.k`, where `d` names a source in more than one query: the
# source the guard reads it from (`meant`) is `t d` in a query nearer the name, or `o d` around it, past a nearer `d`
# whose columns do not include `k`. {D} is the nearer source's alias, {E} the outer one's, {R} the name's qualifier.
# And statements (`meant` `d`) whose `k` the guard cannot place, which reads `t`'s once `t` has a `k`: read bare as a
# column a derived table `d` around it names itself, past the table `t`; or read past a derived table whose columns
# cannot be listed (a COLUMNS pattern over a query over `t`, a UNION BY NAME with a branch over `t`, both DuckDB's).
# Refused in every state. And (`meant` `n`) a name a later branch of a UNION BY NAME brings, which the engine reads in
# `d` whatever `t` has: refused in every state, as the union's names cannot be listed.
WRITTEN = {
    "a scalar subquery": ("t", "SELECT (SELECT max({R}.k) FROM t {D}) AS x FROM o {E}"),
    "a scalar subquery, two levels in": ("t", "SELECT (SELECT (SELECT max({R}.k) FROM t {D}) FROM u) AS x FROM o {E}"),
    "a query in a query over the source": ("t", "SELECT (SELECT (SELECT max({R}.k) FROM u) FROM t {D}) AS x FROM o {E}"),
    "exists": ("t", "SELECT count(*) AS x FROM o {E} WHERE EXISTS (SELECT 1 FROM t {D} WHERE {R}.k = 100)"),
    "in": ("t", "SELECT count(*) AS x FROM o {E} WHERE 100 IN (SELECT {R}.k FROM t {D})"),
    "a subquery's where": ("t", "SELECT (SELECT count(*) FROM t {D} WHERE {R}.k = 100) AS x FROM o {E}"),
    "having": ("t", "SELECT count(*) AS x FROM o {E} GROUP BY id HAVING 100 IN (SELECT {R}.k FROM t {D})"),
    "lateral": ("t", "SELECT max(l.z) AS x FROM o {E} CROSS JOIN LATERAL (SELECT {R}.k AS z FROM t {D}) l"),
    "a derived table": ("t", "SELECT max(q.z) AS x FROM o {E}, (SELECT {R}.k AS z FROM t {D}) q"),
    "a derived table in a subquery": ("t", "SELECT (SELECT max(q.z) FROM (SELECT {R}.k AS z FROM t {D}) q) AS x "
                                           "FROM o {E}"),
    "a with query in a subquery": ("t", "SELECT (WITH c AS (SELECT {R}.k AS z FROM t {D}) SELECT max(z) FROM c) AS x "
                                        "FROM o {E}"),
    "a set operation's branch in a subquery": ("t", "SELECT (SELECT max(z) FROM (SELECT {R}.k AS z FROM t {D} "
                                                    "UNION ALL SELECT -1 FROM u) q) AS x FROM o {E}"),
    "a table by its own name": ("t", "SELECT (SELECT max({R}.k) FROM t{D}) AS x FROM o {E}"),
    "a derived table's column the engine names itself": ("t", "SELECT (SELECT max({R}.k) FROM (SELECT (t.k) FROM t) {D}) "
                                                             "AS x FROM o {E}"),
    "past a derived table": ("o", "SELECT (SELECT {R}.k FROM (SELECT id, v FROM t) {D} WHERE {D}.id = 1) AS x "
                                  "FROM o {E}"),
    "past a derived table over a star": ("o", "SELECT (SELECT {R}.k FROM (SELECT * FROM t) {D} WHERE {D}.id = 1) AS x "
                                              "FROM o {E}"),
    "past a with query": ("o", "WITH c AS (SELECT id, v FROM t) SELECT (SELECT {R}.k FROM c {D} WHERE {D}.id = 1) AS x "
                               "FROM o {E}"),
    "past a derived table a query out": ("o", "SELECT (SELECT (SELECT {R}.k FROM u) FROM (SELECT * FROM t) {D} "
                                              "WHERE {D}.id = 1) AS x FROM o {E}"),
    "a column the engine names, read past a table": ("d", "SELECT (SELECT k + x.v FROM t x WHERE x.id = 1) AS y "
                                                          "FROM (SELECT (o.k) FROM o) d"),
    "a cast the engine names, read past a table": ("d", "SELECT (SELECT k + x.v FROM t x WHERE x.id = 1) AS y "
                                                        "FROM (SELECT CAST(o.k AS INT) FROM o) d"),
    "past a derived table whose columns cannot be listed": ("d", "SELECT (SELECT d.k FROM (SELECT COLUMNS('.*') FROM "
                                                                 "(SELECT * FROM t) x) d WHERE d.id = 1) AS y FROM o d"),
    "bare, past a derived table whose columns cannot be listed": ("d", "SELECT (SELECT k FROM (SELECT COLUMNS('.*') "
                                                                       "FROM (SELECT * FROM t) x) d WHERE d.id = 1) AS y "
                                                                       "FROM o"),
    "past a union by name whose columns cannot be listed": ("d", "SELECT (SELECT d.k FROM (SELECT id FROM t WHERE false "
                                                                 "UNION ALL BY NAME SELECT * FROM t WHERE id = 1) d) AS y "
                                                                 "FROM o d"),
    "bare, past a union by name whose columns cannot be listed": ("d", "SELECT (SELECT k FROM (SELECT id FROM t WHERE "
                                                                       "false UNION ALL BY NAME SELECT * FROM t WHERE "
                                                                       "id = 1) d) AS y FROM o"),
    "a later branch of a union by name": ("n", "SELECT (SELECT max(d.k) FROM (SELECT id FROM t UNION ALL BY NAME "
                                               "SELECT v AS k FROM t) d WHERE d.id = 1) AS y FROM o d"),
    "bare, a later branch of a union by name": ("n", "SELECT (SELECT max(k) FROM (SELECT id FROM t UNION ALL BY NAME "
                                                     "SELECT v AS k FROM t) d WHERE d.id = 1) AS y FROM o"),
}


@dataclass(frozen=True)
class Written:
    shape: str
    meant: str  # `t`, the nearer source, `o`, the outer one; `d` and `n`, refused in every state
    template: str


def written_cells() -> list[Written]:
    return [Written(shape, meant, template) for shape, (meant, template) in WRITTEN.items()]


def render_written(cell: Written, engine: str, apart: bool = False) -> str:
    """The cell's statement for `engine`, every alias `d`; `apart`, with the source the name is meant to read renamed
    `f` and the name with it, which no other source goes by: what the statement means, read on any engine."""
    if cell.shape == "a table by its own name":
        # The nearer source is `t` by its own name, and the outer one goes by `t` too.
        names = dict(D=" f", E="t", R="f") if apart else dict(D="", E="t", R="t")
    elif not apart:
        names = dict(D="d", E="d", R="d")
    elif cell.meant == "t":
        names = dict(D="f", E="d", R="f")
    else:
        names = dict(D="d", E="f", R="f")
    return cell.template.format(**names)


def written_supported(cell: Written, engine: str) -> bool:
    """Whether the cell is run on the engine: SQLite has no LATERAL, and the Oracle run reads none; PostgreSQL alone
    names a cast of a column by the column."""
    if cell.shape == "a cast the engine names, read past a table":
        return engine == "postgres"
    if cell.shape.endswith("whose columns cannot be listed") or cell.meant == "n":
        return engine == "duckdb"  # COLUMNS and BY NAME are DuckDB's
    return not (engine in ("sqlite", "oracle") and cell.shape == "lateral")


def written_schema(cell: Written, state: str) -> dict[str, set[str]]:
    """The snapshot of a state: `fresh` and `dropped` list `t.k` where the name is meant to read `t` (in `dropped` `t`
    has no `k`); `fresh` and `gained` list no `t.k` where it is meant to read `o` (in `gained` `t` has one)."""
    if cell.meant == "t":
        return {**SCHEMA, "t": SCHEMA["t"] | {"k"}}
    return dict(SCHEMA)


def written_gain(cell: Written, state: str) -> str | None:
    """Whether `t` has a column `k` in the state (`setup`'s `gain`)."""
    return "t" if (state == "fresh" and cell.meant == "t") or state == "gained" else None


def written_source(cell: Written, engine: str) -> str | None:
    """The source the engine reads the cell's name from on a current snapshot, the one the guard must read it from:
    the cell's own, but on PostgreSQL, which reads a qualified name from the nearest source of its name alone, none for
    a name meant for `o` past the nearer `d` (PostgreSQL fails it, and the guard refuses it); none for a bare name
    read as a derived table's column past `t` (refused in every state)."""
    return None if (engine == "postgres" and cell.meant == "o") or cell.meant in ("d", "n") else cell.meant


def written_states(cell: Written) -> tuple[str, ...]:
    return ("fresh", "dropped") if cell.meant == "t" else ("fresh", "gained")

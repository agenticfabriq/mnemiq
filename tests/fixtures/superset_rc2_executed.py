"""Writes `superset_rc2_executed.json`: what Superset 7.0.0rc2 would run for statements mnemiq sends it on Oracle and on
PostgreSQL, made by rc2's own code, for `tests/test_superset_executed.py`.

Each statement is prepared as rc2's executor prepares one (`SQLExecutor._prepare_sql` in
`superset/sql/execution/executor.py`): read by `SQLScript(sql, "oracle")`; each table its statement reads given the
case's row rule, qualified by the session schema as `superset.utils.rls.apply_rls` qualifies it, the clause read by the
statement's own `parse_predicate`, and applied by `SQLStatement.apply_rls` with `RLSMethod.AS_SUBQUERY` (Oracle's
`get_rls_method`); the limit, when the case asks one, set by `set_limit_value` with `LimitMethod.FORCE_LIMIT` (Oracle's
`limit_method`); then each statement's `.format()`, the text a dry run answers as `executed_sql` and a run sends.

Each case also carries its `placeholder` rendering: the same, with the placeholder rule the extension's `tables_read`
puts on every table the statement reads (`PLACEHOLDER`, `reads.PLACEHOLDER_RULE`) and no limit, the text that tool
answers as `ruled`. `sizes` records how many bytes `tables_read`'s answer takes, as the tool measures it (its JSON
text), for a probe naming `n` tables of names `width` characters long, which mnemiq sizes its grant probes from.

`postgres` holds the same for PostgreSQL (`POSTGRES_CASES`), read by `SQLScript(sql, "postgresql")`, whose
`get_rls_method` is `AS_SUBQUERY` and whose `limit_method` is `FORCE_LIMIT` too, in the schema `public`. Each of its cases
also carries `tables`: the tables the extension's `tables_read` answers for the statement, rc2's own reading of a text
with no template (`process_jinja_sql` reads each statement's `tables`), each qualified as the tool qualifies it, by the
schema asked and the database's default catalog (`POSTGRES_CATALOG`, on PostgreSQL the database's own name). Its
`sizes` are measured for a grant probe as sent and fenced, each with that catalog and with one of 63 characters, the
longest name PostgreSQL keeps.

Run it again with rc2's own interpreter after an upgrade of Superset or of its sqlglot, and read the diff:

    <Superset's venv>/bin/python tests/fixtures/superset_rc2_executed.py
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import sqlglot
from superset.sql.parse import LimitMethod, RLSMethod, SQLScript

SCHEMA = "shop"
CLAUSE = "region = 'west'"
PLACEHOLDER = "1 = 1"

# Each case: the text mnemiq sends (in Superset's spelling, as `names.for_superset` writes it), the tables a rule is
# put on (by name as rc2 reads them; "*" for every table), and the limit asked, if any.
CASES = {
    "one table under its rule": ('SELECT o.id, o.status FROM orders "O" WHERE o.status = \'open\'', ["*"], None),
    "one table with no rule": ('SELECT o.id, o.status FROM orders "O" WHERE o.status = \'open\'', [], None),
    "a join, one table ruled": (
        'SELECT o.id, c.name FROM orders "O" JOIN customers "C" ON c.id = o.customer_id', ["orders"], None),
    "a CTE, a subquery and a schema": (
        'WITH recent AS (SELECT o.id FROM shop.orders "O" WHERE o.placed > TO_DATE(\'2024-01-01\', \'YYYY-MM-DD\')) '
        'SELECT r.id FROM recent r WHERE EXISTS (SELECT 1 FROM lines "L" WHERE l.order_id = r.id)', ["*"], None),
    "a column qualified by its table's name": ('SELECT orders.id FROM orders "ORDERS" WHERE orders.id > 0', ["*"], None),
    "a sampled table": ('SELECT orders.id FROM orders SAMPLE (10) "ORDERS" WHERE orders.id > 0', ["*"], None),
    "a table read twice": (
        'SELECT a.id FROM orders "A" JOIN orders "B" ON b.parent_id = a.id', ["*"], None),
    "a quoted table": ('SELECT i.qty FROM "OrderItems" "I"', ["*"], None),
    "Superset's limit": ('SELECT o.id FROM orders "O" ORDER BY o.id FETCH FIRST 1000 ROWS ONLY', ["*"], 7),
    "Superset's limit after an offset": (
        'SELECT o.id FROM orders "O" ORDER BY o.id OFFSET 5 ROWS FETCH NEXT 10 ROWS ONLY', [], 7),
    "a subquery's own limit": (
        'SELECT x.id FROM (SELECT o.id FROM orders "O" ORDER BY o.id FETCH FIRST 5 ROWS ONLY) x '
        'FETCH FIRST 10 ROWS ONLY', ["*"], 7),
    "a statement's own limit": ('SELECT o.id FROM orders "O" ORDER BY o.id FETCH FIRST 10 ROWS ONLY', ["*"], None),
    "the proof's probe": (
        'SELECT * FROM (SELECT o.region, COUNT(*) AS n FROM orders "O" GROUP BY o.region) mnemiq_probe WHERE 1 = 0',
        ["*"], None),
    "the proof's probe selecting a constant": (
        'SELECT 1 FROM (SELECT o.id, l.id FROM orders "O" JOIN lines "L" ON l.order_id = o.id) mnemiq_probe '
        'WHERE 1 = 0', ["*"], None),
    # Shapes rc2 may render otherwise than they were sent: each is refused, or shown to read alike.
    "CROSS APPLY": ('SELECT o.id, x.n FROM orders "O" CROSS APPLY '
                    '(SELECT COUNT(*) AS n FROM lines "L" WHERE l.order_id = o.id) x', [], None),
    "OUTER APPLY": ('SELECT o.id, x.n FROM orders "O" OUTER APPLY '
                    '(SELECT COUNT(*) AS n FROM lines "L" WHERE l.order_id = o.id) x', [], None),
    "TO_DATE with its NLS argument": (
        "SELECT o.id FROM orders \"O\" WHERE o.placed > "
        "TO_DATE('01-JAN-2024', 'DD-MON-YYYY', 'NLS_DATE_LANGUAGE = AMERICAN')", [], None),
    "TO_TIMESTAMP with its NLS argument": (
        "SELECT o.id FROM orders \"O\" WHERE o.placed > "
        "TO_TIMESTAMP('01-JAN-2024', 'DD-MON-YYYY', 'NLS_DATE_LANGUAGE = AMERICAN')", [], None),
    "GROUP BY a column named sample": ('SELECT o.region FROM orders "O" GROUP BY o.region, sample', [], None),
    "IS NOT NULL compared": ('SELECT o.id FROM orders "O" WHERE o.shipped IS NOT NULL = 1', [], None),
    "IS NOT NULL compared, as mnemiq prints it": (
        'SELECT o.id FROM orders "O" WHERE (NOT o.shipped IS NULL) = 1', [], None),
    "a subquery's outer-join mark": (
        'SELECT o.id FROM orders "O" WHERE o.id = (SELECT MAX(l.order_id) FROM lines "L")(+)', ["*"], None),
    "a qualifier two tables share": ("SELECT ORDERS.ID FROM shop.orders, orders", ["*"], None),
    "a qualifier two tables share, no rule": ("SELECT ORDERS.ID FROM shop.orders, orders", [], None),
    "a qualifier that would name an outer table": (
        'SELECT 1 AS one FROM orders "T" WHERE EXISTS (SELECT 1 FROM t WHERE t.x = 1)', ["*"], None),
    "a table read in a query and its subquery": (
        'SELECT o.id FROM orders "O" WHERE o.id IN (SELECT p.parent_id FROM orders "P")', [], None),
    "CEIL called by a quoted lower-case name": ('SELECT "ceil"(o.amount) AS a FROM orders "O"', ["*"], None),
    "a built-in type named by a quoted name in a cast": (
        'SELECT CAST(o.amount AS "NUMBER") AS a FROM orders "O"', ["*"], None),
}

POSTGRES_SCHEMA = "public"
POSTGRES_CATALOG = "live"
# A catalog the sizes are measured with too: 63 characters, the longest name PostgreSQL keeps (NAMEDATALEN 64).
LONGEST_CATALOG = "c" * 63
# Each case as `CASES`, as mnemiq sends it to Superset on PostgreSQL: each table it reads as written, since Superset shows
# every name as stored there (`names.for_superset` is the identity), and each read a rule may apply to inside the
# derived table `fence.fence` writes, `(SELECT * FROM <table> OFFSET 0) AS <alias>`, where the case says so.
POSTGRES_CASES = {
    "one table under its rule": ("SELECT o.id, o.status FROM orders AS o WHERE o.status = 'open'", ["*"], None),
    "one table with no rule": ("SELECT o.id, o.status FROM orders AS o WHERE o.status = 'open'", [], None),
    "a fenced table under its rule": (
        "SELECT o.id FROM (SELECT * FROM orders OFFSET 0) AS o WHERE o.status = 'open'", ["*"], None),
    "a join, one table ruled": (
        "SELECT o.id, c.name FROM orders AS o JOIN customers AS c ON c.id = o.customer_id", ["orders"], None),
    "a CTE, a subquery and a schema": (
        "WITH recent AS (SELECT o.id FROM public.orders AS o WHERE o.placed > DATE '2024-01-01') "
        "SELECT r.id FROM recent AS r WHERE EXISTS (SELECT 1 FROM lines AS l WHERE l.order_id = r.id)", ["*"], None),
    "a table with no alias": ("SELECT orders.id FROM orders WHERE orders.id > 0", ["*"], None),
    "a quoted table": ('SELECT i.qty FROM "OrderItems" AS i', ["*"], None),
    "a table read twice": ("SELECT a.id FROM orders AS a JOIN orders AS b ON b.parent_id = a.id", ["*"], None),
    "Superset's limit": ("SELECT o.id FROM orders AS o ORDER BY o.id LIMIT 1000", ["*"], 7),
    "a statement's own limit and offset": ("SELECT o.id FROM orders AS o ORDER BY o.id LIMIT 10 OFFSET 5", ["*"], None),
    "the proof's probe": (
        "SELECT * FROM (SELECT o.region, COUNT(*) AS n FROM orders AS o GROUP BY o.region) AS mnemiq_probe "
        "WHERE 1 = 0", ["*"], None),
    "a grant probe": ('SELECT 1 FROM (SELECT * FROM "orders" OFFSET 0) AS "orders", "OrderItems" WHERE 1 = 0', ["*"],
                      None),
    # PostgreSQL's own syntax, which rc2 renders as mnemiq reads it.
    "casts": ("SELECT o.id::TEXT AS t, CAST(o.amount AS NUMERIC(10, 2)) AS a FROM orders AS o "
              "WHERE o.placed::DATE = '2024-01-01'", ["*"], None),
    "ILIKE and a regular expression": (
        "SELECT o.id FROM orders AS o WHERE o.status ILIKE '%open%' OR o.name ~ '^a'", ["*"], None),
    "DISTINCT ON": ("SELECT DISTINCT ON (o.customer_id) o.customer_id, o.id FROM orders AS o "
                    "ORDER BY o.customer_id, o.id DESC", ["*"], None),
    "an aggregate's FILTER": ("SELECT COUNT(*) FILTER (WHERE o.status = 'open') AS n FROM orders AS o", ["*"], None),
    "a window": ("SELECT o.id, ROW_NUMBER() OVER (PARTITION BY o.customer_id ORDER BY o.placed DESC NULLS LAST) AS rn "
                 "FROM orders AS o", ["*"], None),
    "an interval and the date's parts": (
        "SELECT EXTRACT(YEAR FROM o.placed) AS y, DATE_TRUNC('month', o.placed) AS m FROM orders AS o "
        "WHERE o.placed > CURRENT_DATE - INTERVAL '30 days'", ["*"], None),
    "LATERAL": ("SELECT o.id, x.n FROM orders AS o CROSS JOIN LATERAL "
                "(SELECT COUNT(*) AS n FROM lines AS l WHERE l.order_id = o.id) AS x", ["*"], None),
    "a JSON operator and IS DISTINCT FROM": (
        "SELECT o.id FROM orders AS o WHERE o.data ->> 'k' = 'v' AND o.a IS DISTINCT FROM o.b", ["*"], None),
    # A function in FROM, which rc2 reads as a table with no name (`""`): no dataset is named so, so no rule is put on it.
    "a function in FROM": ("SELECT g, REPEAT('x', 3) AS wide FROM GENERATE_SERIES(1, 10) AS g ORDER BY g", [], None),
    "a function in FROM beside a table": (
        "SELECT o.id, g FROM orders AS o CROSS JOIN GENERATE_SERIES(1, 3) AS g", ["orders"], None),
    "a function neither models in FROM": ("SELECT f.key FROM jsonb_each('{}'::jsonb) AS f", [], None),
    "ordered aggregates": ("SELECT STRING_AGG(o.status, ',' ORDER BY o.status) AS s, "
                           "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY o.amount) AS med FROM orders AS o", ["*"], None),
    "a CTE over a fenced table": (
        "WITH recent AS (SELECT o.id FROM (SELECT * FROM orders OFFSET 0) AS o WHERE o.placed > DATE '2024-01-01') "
        "SELECT r.id FROM recent AS r", ["*"], None),
    # Functions neither sqlglot models, each name written bare: rc2 renders each in upper case.
    "functions neither models, in either case": (
        "SELECT age(o.placed) AS a, AGE(o.shipped) AS b, Make_Date(2024, 1, 1) AS d FROM orders AS o", ["*"], None),
    # A built-in called by a quoted name, which the engine reads as written: rc2 renders each by its name bare.
    "a built-in called by a quoted lower-case name": ('SELECT "abs"(o.amount) AS a FROM orders AS o', ["*"], None),
    "a built-in called by a quoted upper-case name": ('SELECT "ABS"(o.amount) AS a FROM orders AS o', ["*"], None),
    "CEIL called by a quoted name": ('SELECT "CEIL"(o.amount) AS a FROM orders AS o', ["*"], None),
    "CEIL called by a quoted name in a function in FROM": (
        'SELECT g FROM GENERATE_SERIES(1, "CEIL"(3.2)) AS g', [], None),
    "COALESCE called by a quoted name": ('SELECT "coalesce"(o.amount, 0) AS a FROM orders AS o', ["*"], None),
    # A built-in type named by a quoted name where a statement casts, which the engine reads as written: rc2 renders
    # each by its name bare.
    "a built-in type named by a quoted name in a cast": (
        'SELECT CAST(o.amount AS "INTEGER") AS a FROM orders AS o', ["*"], None),
    "a built-in type named by a quoted name after ::": ('SELECT o.amount::"int4" AS a FROM orders AS o', ["*"], None),
}


def executed(sent: str, ruled: list[str], limit: int | None, clause: str = CLAUSE, *, engine: str = "oracle",
             schema: str = SCHEMA) -> str:
    script = SQLScript(sent, engine)
    [statement] = script.statements
    predicates = {table.qualify(catalog=None, schema=schema): [statement.parse_predicate(clause)]
                  for table in statement.tables if "*" in ruled or table.table in ruled}
    statement.apply_rls(None, schema, predicates, RLSMethod.AS_SUBQUERY)
    if limit is not None and not script.has_mutation():
        statement.set_limit_value(limit, LimitMethod.FORCE_LIMIT)
    return statement.format()


def probe_names(n: int, width: int) -> list[str]:
    """The `n` stored names of `width` characters a size is measured for: `T0000`, `T0001`, ... padded with `X`."""
    return [(f"T{i:04d}" + "X" * width)[:width] for i in range(n)]


def sizes() -> list[dict]:
    """The bytes of `tables_read`'s answer, `{"tables": [...], "ruled": ...}` as the tool measures it (its JSON text,
    `reads._size`), for a grant probe naming `n` tables (`probe_names`), as mnemiq sends one on Oracle:
    `SELECT 1 FROM name "NAME", ... WHERE 1 = 0`, each name in Superset's spelling aliased by its stored one."""
    found = []
    for n, width in ((1, 5), (1, 30), (100, 8), (300, 8), (100, 30), (100, 128), (50, 128)):
        probe = "SELECT 1 FROM " + ", ".join(f'{name.lower()} "{name}"' for name in probe_names(n, width)) \
            + " WHERE 1 = 0"
        [statement] = SQLScript(probe, "oracle").statements
        tables = sorted(statement.tables, key=lambda t: t.table)
        answer = {"tables": [{"catalog": None, "schema": SCHEMA, "table": t.table} for t in tables],
                  "ruled": executed(probe, ["*"], None, PLACEHOLDER)}
        found.append({"n": n, "width": width, "bytes": len(json.dumps(answer).encode())})
    return found


def postgres_sizes() -> list[dict]:
    """`sizes` on PostgreSQL: a grant probe as mnemiq sends one there, `SELECT 1 FROM "name", ... WHERE 1 = 0`, each
    name stored in lower case and quoted, with no alias, and the same probe `fenced`, each table read through the
    derived table mnemiq reads a table a row rule may apply to through, `(SELECT * FROM "name" OFFSET 0) AS "name"`;
    each measured with every table qualified by `catalog`, `POSTGRES_CATALOG` and `LONGEST_CATALOG`."""
    found = []
    for n, width in ((1, 5), (1, 30), (100, 8), (300, 8), (100, 30), (100, 63), (50, 63)):
        names = [name.lower() for name in probe_names(n, width)]
        for fenced in (False, True):
            reads = [f'(SELECT * FROM "{name}" OFFSET 0) AS "{name}"' if fenced else f'"{name}"' for name in names]
            probe = "SELECT 1 FROM " + ", ".join(reads) + " WHERE 1 = 0"
            [statement] = SQLScript(probe, "postgresql").statements
            tables = sorted(statement.tables, key=lambda t: t.table)
            ruled = executed(probe, ["*"], None, PLACEHOLDER, engine="postgresql", schema=POSTGRES_SCHEMA)
            for catalog in (POSTGRES_CATALOG, LONGEST_CATALOG):
                answer = {"tables": [{"catalog": catalog, "schema": POSTGRES_SCHEMA, "table": t.table}
                                     for t in tables], "ruled": ruled}
                found.append({"n": n, "width": width, "fenced": fenced, "catalog": catalog,
                              "bytes": len(json.dumps(answer).encode())})
    return found


def postgres() -> dict:
    cases = {}
    for name, (sent, ruled, limit) in POSTGRES_CASES.items():
        script = SQLScript(sent, "postgresql")
        [statement] = script.statements
        read = sorted({table.qualify(catalog=POSTGRES_CATALOG, schema=POSTGRES_SCHEMA) for table in statement.tables},
                      key=lambda t: (t.catalog or "", t.schema or "", t.table))
        cases[name] = {"sent": sent, "ruled": sorted(t.table for t in statement.tables if "*" in ruled
                                                     or t.table in ruled),
                       "limit": limit, "tables": [[t.catalog, t.schema, t.table] for t in read],
                       "executed": executed(sent, ruled, limit, engine="postgresql", schema=POSTGRES_SCHEMA),
                       "placeholder": executed(sent, ["*"], None, PLACEHOLDER, engine="postgresql",
                                               schema=POSTGRES_SCHEMA)}
    return {"schema": POSTGRES_SCHEMA, "catalog": POSTGRES_CATALOG, "cases": cases, "sizes": postgres_sizes()}


def main() -> None:
    cases = {}
    for name, (sent, ruled, limit) in CASES.items():
        script = SQLScript(sent, "oracle")
        [statement] = script.statements
        cases[name] = {"sent": sent, "ruled": sorted(t.table for t in statement.tables if "*" in ruled
                                                     or t.table in ruled),
                       "limit": limit, "executed": executed(sent, ruled, limit),
                       "placeholder": executed(sent, ["*"], None, PLACEHOLDER)}
    out = {"superset": version("apache-superset"), "sqlglot": sqlglot.__version__, "schema": SCHEMA,
           "clause": CLAUSE, "placeholder": PLACEHOLDER, "cases": cases, "sizes": sizes(), "postgres": postgres()}
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

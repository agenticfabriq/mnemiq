"""A statement for each place in DuckDB's grammar where an expression, a query or a table may stand in a read or a write
of rows, a second table of the same name standing there: `FORMS`, by the place, a rule of the grammar DuckDB 1.5.4's own
parser for completions carries and which of the expressions, queries and tables of the rule it is. In `WITHOUT` are the places
where DuckDB plans no such statement, and in `REFUSED` one mnemiq refuses whatever it reads.

To make the three again for another release of DuckDB: read the text of its grammar (`Rule <- ...`) out of its `autocomplete`
extension, follow the rules from `SelectStatement`, `InsertStatement`, `UpdateStatement`, `DeleteStatement` and
`MergeIntoStatement`, and take each place in those where an expression, a query or a table stands, numbered as it comes in
its rule. `tests/test_pg_locks.py` tells where DuckDB plans one of `WITHOUT` by now.

`{p}` stands before the first table, `{c}` for the catalog of the second, `{t}` for the second table, `{e}` for an
expression reading it and `{q}` for a query of it.

And the names DuckDB answers for itself where no table has them (`OWN_NAMES`), the files it reads by theirs (`FILES`), and
the ways to write a name where a table may stand (`SPELLINGS`)."""

import contextlib

import duckdb

SECOND = "{c}.other.t_case"
READING = "(SELECT max(o.id) FROM {c}.other.t_case AS o)"
QUERY = "SELECT o.id FROM {c}.other.t_case AS o"


def written(form: str, prefix: str, catalog: str) -> str:
    return (form.replace("{e}", READING).replace("{q}", QUERY).replace("{t}", SECOND)
            .replace("{p}", prefix).replace("{c}", catalog))


FORMS = {
    # -- where an expression stands in a SELECT
    "ReplaceEntry.1": "SELECT * REPLACE ({e} AS id) FROM {p}t_case",
    "ColumnsExpression.1": "SELECT COLUMNS(* REPLACE ({e} AS id)) FROM {p}t_case",
    "UnpackExpression.1": "SELECT coalesce(UNPACK(COLUMNS(* REPLACE ({e} AS id))::VARCHAR)) FROM {p}t_case",
    "ColIdExpression.1": "SELECT k: {e} FROM {p}t_case", "ExpressionAsCollabel.1": "SELECT {e} AS k FROM {p}t_case",
    "ExpressionOptIdentifier.1": "SELECT {e} k, id FROM {p}t_case",
    "WhereClause.1": "SELECT id FROM {p}t_case WHERE id < {e}", "HavingClause.1": "SELECT n FROM {p}t_case GROUP BY n HAVING n < {e}",
    "QualifyClause.1": "SELECT id FROM {p}t_case QUALIFY row_number() OVER (ORDER BY id) < {e}",
    "GroupByExpression.1": "SELECT count(*) FROM {p}t_case GROUP BY id + {e}",
    "CubeOrRollupClause.1": "SELECT count(*) FROM {p}t_case GROUP BY CUBE (id, id + {e})",
    "GroupingExpression.1": "SELECT GROUPING(id), count(*) FROM {p}t_case GROUP BY GROUPING SETS ((id), (id + {e}))",
    "OrderByExpression.1": "SELECT id FROM {p}t_case ORDER BY id + {e}", "LimitExpression.1": "SELECT id FROM {p}t_case LIMIT {e}",
    "OffsetValue.1": "SELECT id FROM {p}t_case OFFSET {e} ROWS", "DistinctOnTargets.1": "SELECT DISTINCT ON (id + {e}) id FROM {p}t_case",
    "ValuesExpressions.1": "SELECT * FROM (VALUES ({e})) AS v, {p}t_case", "OnClause.1": "SELECT a.id FROM {p}t_case AS a JOIN {p}u AS b ON a.id < {e}",
    # -- in an expression
    "FilterClause.1": "SELECT count(*) FILTER (WHERE id < {e}) FROM {p}t_case", "ParenthesisExpression.1": "SELECT (id, {e}) FROM {p}t_case",
    "CastExpression.1": "SELECT CAST({e} AS VARCHAR) FROM {p}t_case", "SubqueryExpression.1": "SELECT id FROM {p}t_case WHERE NOT EXISTS ({q})",
    "CaseExpression.1": "SELECT CASE {e} WHEN id THEN 1 END FROM {p}t_case",
    "CaseWhenThen.1": "SELECT CASE WHEN id < {e} THEN 1 END FROM {p}t_case", "CaseWhenThen.2": "SELECT CASE WHEN id < 2 THEN {e} END FROM {p}t_case",
    "CaseElse.1": "SELECT CASE WHEN id < 2 THEN 1 ELSE {e} END FROM {p}t_case",
    "IntervalParameter.1": "SELECT INTERVAL ({e}) DAYS FROM {p}t_case",
    "FrameExpression.1": "SELECT sum(id) OVER (ORDER BY id ROWS BETWEEN {e} PRECEDING AND CURRENT ROW) FROM {p}t_case",
    "WindowPartition.1": "SELECT sum(id) OVER (PARTITION BY id + {e}) FROM {p}t_case", "ArrayParensSelect.1": "SELECT ARRAY({q}) FROM {p}t_case",
    "BoundedListExpression.1": "SELECT [id, {e}] FROM {p}t_case", "StructField.1": "SELECT {'a': {e}} FROM {p}t_case",
    "MapStructField.1": "SELECT MAP {{e}: id} FROM {p}t_case", "MapStructField.2": "SELECT MAP {id: {e}} FROM {p}t_case",
    "ListComprehensionExpression.2": "SELECT [x + 1 FOR x IN [{e}]] FROM {p}t_case",
    "ParensExpression.1 SingleExpression.1 PrefixExpression.1 BaseExpression.1": "SELECT - ({e}) FROM {p}t_case",
    "Expression.1 LambdaArrowExpression.1 SingleArrowPair.1": "SELECT '[7, 8]'::JSON -> ({e}) FROM {p}t_case",
    "LogicalOrExpression.1": "SELECT {e} < 0 OR id = 1 FROM {p}t_case", "LogicalOrExpression.2": "SELECT id = 1 OR id < {e} FROM {p}t_case",
    "LogicalAndExpression.1": "SELECT {e} > 0 AND id = 1 FROM {p}t_case", "LogicalAndExpression.2": "SELECT id = 1 AND id < {e} FROM {p}t_case",
    "LogicalNotExpression.1 IsExpression.1": "SELECT NOT {e} IS NULL FROM {p}t_case",
    "IsDistinctFromExpression.1": "SELECT {e} IS DISTINCT FROM id FROM {p}t_case", "IsDistinctFromExpression.2": "SELECT id IS DISTINCT FROM {e} FROM {p}t_case",
    "ComparisonExpression.1": "SELECT {e} = id FROM {p}t_case", "ComparisonExpression.2": "SELECT id = {e} FROM {p}t_case",
    "BetweenInLikeExpression.1": "SELECT {e} BETWEEN 1 AND id FROM {p}t_case", "LikeClause.1": "SELECT 'a' LIKE {e}::VARCHAR FROM {p}t_case",
    "EscapeClause.1": "SELECT 'a' LIKE 'b' ESCAPE left({e}::VARCHAR, 1) FROM {p}t_case", "InExpression.1": "SELECT id IN [{e}] FROM {p}t_case",
    "InExpressionList.1": "SELECT id FROM {p}t_case WHERE id IN (1, {e})", "InSelectStatement.1": "SELECT id FROM {p}t_case WHERE id IN ({q})",
    "BetweenClause.1": "SELECT id BETWEEN {e} AND 9 FROM {p}t_case", "BetweenClause.2": "SELECT id BETWEEN 1 AND {e} FROM {p}t_case",
    "OtherOperatorExpression.1": "SELECT {e}::VARCHAR || 'a' FROM {p}t_case", "OtherOperatorExpression.2": "SELECT 'a' || {e} FROM {p}t_case",
    "BitwiseExpression.1": "SELECT {e} & 1 FROM {p}t_case", "BitwiseExpression.2": "SELECT id | {e} FROM {p}t_case",
    "AdditiveExpression.1": "SELECT {e} + 1 FROM {p}t_case", "AdditiveExpression.2": "SELECT id - {e} FROM {p}t_case",
    "MultiplicativeExpression.1": "SELECT {e} * 1 FROM {p}t_case", "MultiplicativeExpression.2": "SELECT id * {e} FROM {p}t_case",
    "ExponentiationExpression.1": "SELECT {e} ^ 1 FROM {p}t_case", "ExponentiationExpression.2": "SELECT id ^ {e} FROM {p}t_case",
    "CollateExpression.1": "SELECT {e}::VARCHAR COLLATE nocase FROM {p}t_case",
    "AtTimeZoneExpression.1": "SELECT to_timestamp({e}) AT TIME ZONE 'UTC' FROM {p}t_case",
    "AtTimeZoneExpression.2": "SELECT TIMESTAMP '2020-01-01' AT TIME ZONE left('UTC' || {e}, 3) FROM {p}t_case",
    "SliceBound.1": "SELECT [1, 2, 3][{e}] FROM {p}t_case", "EndSliceBound.1": "SELECT [1, 2, 3][1:{e}] FROM {p}t_case",
    "StepSliceBound.1": "SELECT [1, 2, 3][1:3:{e}] FROM {p}t_case", "CoalesceExpression.1": "SELECT COALESCE(id, {e}) FROM {p}t_case",
    "ExtractExpression.1": "SELECT EXTRACT(year FROM to_timestamp({e})) FROM {p}t_case",
    "NullIfExpression.1": "SELECT NULLIF({e}, id) FROM {p}t_case", "NullIfExpression.2": "SELECT NULLIF(id, {e}) FROM {p}t_case",
    "PositionExpression.1": "SELECT POSITION(({e}::VARCHAR) IN 'a') FROM {p}t_case", "PositionExpression.2": "SELECT POSITION('a' IN ({e}::VARCHAR)) FROM {p}t_case",
    "RowExpression.1": "SELECT ROW(id, {e}) FROM {p}t_case", "SubstringExpressionList.1": "SELECT SUBSTRING('abc', {e}) FROM {p}t_case",
    "SubstringParameters.1": "SELECT SUBSTRING({e}::VARCHAR FROM 1 FOR 2) FROM {p}t_case",
    "SubstringParameters.2": "SELECT SUBSTRING('abc' FROM {e} FOR 2) FROM {p}t_case", "SubstringParameters.3": "SELECT SUBSTRING('abc' FROM 1 FOR {e}) FROM {p}t_case",
    "TrimExpression.1": "SELECT TRIM({e}::VARCHAR) FROM {p}t_case", "TrimSource.1": "SELECT TRIM(BOTH {e}::VARCHAR FROM 'a') FROM {p}t_case",
    "FunctionArgument.1": "SELECT abs({e}) FROM {p}t_case",
    # -- where a query or a table stands in a FROM clause
    "SelectStatement.1 SelectParens.1": "({q}) UNION ALL (SELECT id FROM {p}t_case)", "TableStatement.1": "SELECT * FROM {p}t_case, (TABLE {t}) AS q",
    "CTEBodyContent.1": "WITH q AS MATERIALIZED ({q}) SELECT * FROM {p}t_case, q", "ShowSelect.1": "SELECT * FROM {p}t_case, (SUMMARIZE {q}) AS q",
    "ShowQualifiedName.1": "SELECT * FROM {p}t_case, (SUMMARIZE {t}) AS q", "TableRef.1": "SELECT * FROM {t} JOIN {p}t_case AS b ON true",
    "TableSubquery.1 SubqueryReference.1": "SELECT * FROM {p}t_case AS a, LATERAL ({q} WHERE o.id > a.id) AS q",
    "BaseTableRef.1 FromClause.1": "SELECT * FROM {p}t_case AS a, {t} AS b TABLESAMPLE 100%", "ParensTableRef.1": "SELECT a.id FROM ({t} AS a CROSS JOIN {p}t_case AS b)",
    "RegularJoinClause.1": "SELECT a.id FROM {p}t_case AS a ASOF JOIN {t} AS b ON a.id >= b.id", "JoinWithoutOnClause.1": "SELECT * FROM {p}t_case POSITIONAL JOIN {t}",
    "PivotStatement.1": "SELECT * FROM {p}t_case, (FROM {t} PIVOT (count(c) FOR id IN (1, 55))) AS q",
    "UnpivotStatement.1": "SELECT * FROM {p}t_case, (UNPIVOT {t} ON id INTO NAME a VALUE b) AS q",
    # -- the same table by a join that DuckDB's binder needs the tables for
    "RegularJoinClause.1 TableRef.1": "SELECT a.id FROM {p}t_case AS a JOIN {t} AS b USING (id)",
    # -- in a write of rows
    "UpdateSetElement.1 BaseTableSet.1": "UPDATE {p}w SET n = {e}", "UpdateSetTuple.1 BaseTableAliasSet.1": "UPDATE {p}w AS x SET (n) = ({e})",
    "InsertTarget.1 InsertValues.1": "INSERT INTO {p}w SELECT id, {e} FROM {p}t_case", "TargetOptAlias.1 DeleteUsingClause.1": "DELETE FROM {p}w AS x USING {t} AS b WHERE x.id = b.id",
    "InsertValuesList.1": "MERGE INTO {p}w AS x USING {p}t_case AS b ON x.id = b.id WHEN NOT MATCHED THEN INSERT VALUES (b.id, {e})",
    "ErrorMatchClause.1": "MERGE INTO {p}w AS x USING {p}t_case AS b ON x.id = b.id WHEN MATCHED THEN ERROR {e}::VARCHAR",
    "AndExpression.1": "MERGE INTO {p}w AS x USING {p}t_case AS b ON x.id = b.id WHEN MATCHED AND x.n < {e} THEN DELETE",
    "MergeIntoUsingClause.1": "MERGE INTO {p}w AS x USING {t} AS b ON x.id = b.id WHEN MATCHED THEN UPDATE SET n = 3",
}
# In an INSERT, an UPDATE or a DELETE of the same table: a query of it that reads the second in a place passed by.
WRITES = ("INSERT INTO {p}w SELECT q.id, 1 FROM (SELECT * REPLACE ({e} AS id) FROM {p}t_case) AS q",
          "UPDATE {p}w SET n = 1 FROM (SELECT * REPLACE ({e} AS id) FROM {p}t_case) AS q WHERE q.id = w.id",
          "DELETE FROM {p}w USING (SELECT * REPLACE ({e} AS id) FROM {p}t_case) AS q WHERE q.id = w.id")
# DuckDB runs a query while it plans, to have the columns of a PIVOT from it, and gives it no text: the statement is refused.
REFUSED = {
    "PivotColumnSubquery.1 PivotColumnSubquery.2": "SELECT * FROM (PIVOT {p}t_case ON id IN ({q}) USING count(c)) AS q",
}
WITHOUT = {
    "PivotHeader.1": "SELECT * FROM (FROM {p}t_case PIVOT (count(c) FOR (id + {e}) IN (1, 55))) AS q",
    "BitType.1": "SELECT '1'::BIT({e}) FROM {p}t_case", "GeometryType.1": "SELECT NULL::GEOMETRY({e}) FROM {p}t_case",
    "TypeModifiers.1": "SELECT 1::DECIMAL({e}, 1) FROM {p}t_case", "SquareBracketsArray.1": "SELECT [1]::INTEGER[{e}] FROM {p}t_case",
    "CollateExpression.2": "SELECT 'a' COLLATE ({e}) FROM {p}t_case",
    "PivotColumnEntryInternal.1": "SELECT * FROM (PIVOT {p}t_case ON (id + {e}) USING count(c)) AS q",
    "ListComprehensionExpression.1": "SELECT [x + {e} FOR x IN [1]] FROM {p}t_case", "ListComprehensionFilter.1": "SELECT [x FOR x IN [1] IF x < {e}] FROM {p}t_case",
    "LambdaExpression.1": "SELECT list_transform([1], LAMBDA x: x + {e}) FROM {p}t_case", "TryExpression.1": "SELECT TRY({e}) FROM {p}t_case",
    "NamedParameter.1": "SELECT * FROM {p}t_case, unnest([[1]], max_depth := {e})", "AtSpecifier.1": "SELECT * FROM {p}t_case AT (VERSION => {e})",
    "CTEBodyContent.2": "WITH q AS (DELETE FROM {p}w WHERE id < {e} RETURNING id) SELECT * FROM {p}t_case, q",
}


def _own_names() -> list[str]:
    """The names DuckDB finds something of its own by where no table has them, as an empty database of it says itself."""
    con, found = duckdb.connect(), []
    for (name,) in con.execute("SELECT DISTINCT view_name FROM duckdb_views() WHERE internal ORDER BY ALL").fetchall():
        with contextlib.suppress(duckdb.CatalogException):
            con.execute(f'EXPLAIN FROM "{name}"')
            found.append(name)
    return found


OWN_NAMES, FILES = _own_names(), ["there.csv", "there.json", "there.parquet"]
# `{n}` stands for the name, `{N}` for it in capitals, `{x}` for it in escapes and `{t}` for a table there is.
SPELLINGS = {
    "plain": "SELECT * FROM {n}", "in quotes": 'SELECT * FROM "{n}"', "in other letters": 'SELECT * FROM "{N}"',
    "a string": "SELECT * FROM '{n}'", "a string of dollars": "SELECT * FROM $${n}$$", "a string of escapes": "SELECT * FROM E'{x}'",
    "an alias": 'SELECT a.* FROM "{n}" AS a', "in a REPLACE": 'SELECT * REPLACE ((SELECT count(*) FROM "{n}") AS id) FROM {t}',
    "a view's place": 'WITH q AS (SELECT * FROM "{n}") SELECT * FROM q', "a join": 'SELECT a.id FROM {t} AS a, "{n}"',
    "a condition never met": 'SELECT * FROM "{n}" WHERE false', "a join never met": 'SELECT a.id FROM {t} AS a LEFT JOIN "{n}" ON false',
    "no row": 'SELECT * FROM "{n}" LIMIT 0', "a subquery": 'SELECT id FROM {t} WHERE EXISTS (FROM "{n}")',
    "a query in a string": "SELECT * FROM query('FROM \"{n}\"')", "a name in a string": "SELECT * FROM query_table('{n}')"}


def spelled(form: str, name: str, table: str) -> str:
    return form.format(n=name, N=name.upper(), x="".join(f"\\x{ord(letter):02x}" for letter in name), t=table)


def make_files() -> None:
    """Make the files of `FILES`, each with a row, where DuckDB looks for one named so."""
    con = duckdb.connect()
    for name in FILES:
        con.execute(f"COPY (SELECT 1 AS id) TO '{name}'")
        assert con.execute(f'SELECT id FROM "{name}"').fetchall() == [(1,)]

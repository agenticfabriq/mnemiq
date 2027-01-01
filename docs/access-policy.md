# Access policy

mnemiq scopes everything to the asking identity: the tables retrieval may show, the columns a card
names, and the SQL the deciders approve. The policy is a JSON file named by `MNEMIQ_AUTHZ_PATH`.
If it cannot be read, every role is denied, and the error is logged.

## The file

```json
{
  "roles": {
    "analyst": ["customer", "product", "order_line"],
    "store1_manager": {
      "read": ["store", "staff", "inventory", "rental", "payment", "customer"],
      "pii_clearance": [],
      "pii_mask": ["pii"],
      "row_filters": {
        "store": "store_id = 1",
        "staff": "store_id = 1",
        "inventory": "store_id = 1",
        "customer": "store_id = 1",
        "rental": "inventory_id IN (SELECT inventory_id FROM inventory WHERE store_id = 1)",
        "payment": "customer_id IN (SELECT customer_id FROM customer WHERE store_id = 1)"
      }
    }
  }
}
```

A role given as a list grants read access to those tables. A role given as an object grants these:

- `read` and `write`: the tables it may read and write. A writable table is always readable.
- Column classification:
  - A column classified `pii` or `phi` is read raw where `pii_clearance` lists every level it carries.
  - It is masked where each of its levels is in `pii_clearance` or `pii_mask`. A masked column may be selected, but not used in a filter, join, grouping, ordering or aggregate.
  - Otherwise it is denied.
  - A column enrichment could not classify is read as if it carried both, so only a role cleared for `pii` and `phi` reads it raw. See [Where a column's level comes from](#where-a-columns-level-comes-from).
  - A write sets only a column read raw: an UPDATE's SET, an INSERT's column list (and the output names of a DuckDB `INSERT ... BY NAME` source), and an upsert's conflict target and update may name no masked or denied column. An INSERT that gives values without listing the columns they go to writes every column of its table, so it is refused where the table has a masked or denied column, or a column the snapshot does not list (one added at the source since it was read). The left side of each SET item, an UPDATE's or an upsert's, must be the column's name or a parenthesised list of names; anything else, a quoted string among them, is refused, since some engines read a string there as a column's name. A query inside an INSERT's RETURNING or upsert, a VALUES list included, is refused, whatever it names, since it can read the row written or met.
- `row_filters`: the rows of a table this role may see.

An identity holding several roles may read every table any of them grants. Two roles filtering the same table combine with `OR`. A filter one role sets still applies when another role grants the same table without one.

**Name a table as the source stores it.** Oracle stores an unquoted `customer` as `CUSTOMER` and Postgres stores an unquoted `Customer` as `customer`, so that is the spelling a grant and the snapshot use. The deciders approve a table only where the engine reads it as a name the identity holds, written as it is stored. On Oracle, `FROM customer` against a grant on `CUSTOMER` is refused with the spelling to write instead. A grant on a quoted lowercase `customer` is read only by `FROM "customer"`, since Oracle reads the unquoted name as `CUSTOMER`, which may be another table.

## Where a column's level comes from

**The model gives it during `mnemiq enrich`: `pii`, `phi`, or `none` for neither.** A column its reply gives no level for is asked about once more. One still without a level is unclassified, as is every column whose call failed. mnemiq does not take that to mean the column is safe to show: it needs clearance for both levels, and enrichment keeps none of its codes and no name read from it.

**`mnemiq enrich` names every unclassified column, and gives the command that classifies them.** If the call failed, enrich those tables again. To redo only them, list them alone under the source's `"tables"` (and in `"exact_tables"`, if you use it, only patterns that match one of them), run `mnemiq enrich --add`, then list all your tables again. If the model cannot tell, as with a name it cannot decode, certify the column's level first.

**A certified record decides the level where it names who certified it.** One that names nobody, or only blank space, can only add to what a column needs. Its `none` never replaces the model's `pii` or `phi`, and if it says `pii` where the model says `phi`, reading the column takes both.

**Enrich again after upgrading.** A snapshot made before mnemiq had this rule does not record which columns the model gave no level for, so they are read as not personal until their tables are enriched again. `mnemiq enrich --add` enriches only the tables listed and keeps every other as it was.

**An example question is shown only to someone who may read what it could name.** A snapshot can hold questions with the SQL that answers each, certified in Verity or written by the model (`MNEMIQ_ENRICH_EXAMPLES`). The opening screen offers a few, and the model is shown those most like the question asked. In both places:

- A question whose SQL reads a column someone may not read raw is not shown to them.
- One the model wrote can name anything it was shown about its table. So it is shown only to someone who reads every column of that table and of each table its SQL reads, and who is granted every table joined to it and reads the columns of those joins. Where its table carries a database comment, the joins could not be read, or several sources are served as one, it is shown only to someone from whom nothing is withheld.
- One a person certified, and a correction a person approved, is held to its SQL. Whoever certifies a question chooses its words for everyone who may read what it reads.

In Superset mode no column is hidden by its level, since Superset decides who reads what. There `--add` needs `--for-superset` for an Oracle source, and is not available for one enriched through Superset: run `mnemiq enrich` again.

## Row filters

**A filter is a predicate on its own table.** It may read another table only inside a subquery, as `rental` and `payment` do above. That subquery is resolved against the whole source, not against the caller's grants: an entitlements table is the usual case, and the caller is never granted one. In a federation it names a table by its catalog (`crm.customers`), and may write a column with the catalog, the schema, or both (`crm.main.customers.id`). Inside a subquery a name alone is a column of the subquery's own table where that has one, and the filtered row's only where it has none, as in any SQL; `id IN (SELECT ...)` compares with the filtered row's `id` outside it. Two tables of one name in one FROM need an alias each. A table or a column the filter may not read, or a name that two tables hold, refuses the filter, and the log says which name.

**A filtered table shows nothing enrichment read from its rows.** Enrichment reads every table's rows, or the statistics the source keeps of them, past every filter. So to an identity whose filter applies to a table, its card, in the schema view and in the model's prompt, leaves out its code lists and their meanings, the code scheme they bound, its column descriptions, its table facts and its counts, and neither the model nor the opening screen is offered an example that reads it, nor the values of a metric's dimension on it. The same holds for a view whose definition mnemiq read, when it discovered the source's views, and found to read a filtered table, directly or through other views, or could not read, which is a view a query is refused for; for a table whose code list carries the labels of either, read from it as a lookup; and, since it cannot say whose labels it carries, for one whose lookup's join the snapshot does not record, which mnemiq names in its log when it loads the snapshot. Where mnemiq cannot tell which objects are views, because discovering the source's views failed or no discovery is recorded, any object may be a view over a filtered table, so an identity with a row filter is shown none of it for any table or view. Its names, types, classifications and the database's comments stay. Nothing is taken out of any other table's card for a filter, and nothing at all for an identity with no row filter; its grants and column policy still apply.

**A filter is written in the source's own SQL.** It is applied only to a statement decided as the engine that runs it, which is how every mnemiq entry point decides. Translated between dialects, a filter can keep a row it means to remove: DuckDB's `greatest` and `concat` skip a NULL argument, and SQLite's and MySQL's give NULL. So a statement decided in one dialect for another engine is refused on a table with a filter. That applies when you call `decide` directly with a `dialect` and `target` that differ, and its defaults (DuckDB for Postgres) are such a pair. Masks are not translated text and still apply.

**A filter runs as you wrote it.** mnemiq parses a filter to check what it reads, and puts your text into the statement, in parentheses and closed on a line of its own, never its parser's reprint of it: a reprint can drop what the parser has no place for, such as the null ordering of DuckDB's `list_reverse_sort`. A closing semicolon is left off, and a trailing `--` comment ends at that line. Under federation, a table the filter reads as `catalog.table` is written `catalog.schema.table`, as the statement's own tables are.

**The tables a filter names are the source's own,** whatever a statement calls its `WITH` queries: where a filter is applied, they are sent under names of mnemiq's own, which begin with `mnemiq_with`, so give no table of the source such a name. On Oracle, a `WITH` query that reads its own name, or a later one's, is refused there, with a request to rename it, but for the recursive part of a query written `WITH RECURSIVE`.

**Write every name so its parser reads it as one.** The engine runs your text and the checks read its parse, so a filter holding a word the parse drops or reads as a date part, where the engine could read a column, is refused as not a valid predicate: in `date_diff(day, a, b)` DuckDB reads `day` as a column the checks never saw. Write a date part or a constant quoted, `date_diff('day', a, b)`. A word the engine reserves, and a keyword where no name can stand, are fine. The caller is told only that the policy is not valid; the server's log names the words.

**Text holding `sqlglot.meta` or `sqlglot.anonymous` is refused.** The parser mnemiq uses reads either as instructions rather than as text, so anywhere in a statement, a row filter or a view's body, in a comment, a quoted name or a literal, it is refused: a filter holding it as not a valid predicate, a view whose body holds it as a view mnemiq cannot read, and a read or a write holding it with a request to remove it. A read or a write whose parse holds a value the parser was not seen to set on that kind of node is refused as a statement mnemiq cannot read as written, with a request to write it another way. Any other comment is accepted.

**A filter applies to its own table and nothing else.** Nothing in a policy says that a payment belongs to a customer, so filtering `customer` leaves `payment` readable in full. At startup, mnemiq checks each declared role on its own and logs each granted table, and each granted view, whose rows hang off a filtered table through foreign keys but carry no filter of their own. With a control-plane connection configured (`MNEMIQ_CONTROL_DSN`), it checks again when the snapshot changes. Most of what it names is a hole the policy author meant to close; a view the deciders refuse anyway can be named too. A gap that appears only when one identity holds two roles together is not logged: one role granting `payment` unfiltered, another filtering `customer`.

**Filters intersect across a join.** A query joining several filtered tables sees only rows that pass every filter. The engine applies exactly what the policy says, and the result can still differ from what its author meant.

Here is a Pagila example, using the policy above:
- `rental` is filtered by the store that owns the inventory, and `payment` by the customer's store.
- So in store 1's sales, a payment is kept only when its customer belongs to store 1 as well. A store-2 customer renting store-1 inventory drops out, and in Pagila that is a large share of store 1's sales.
- If "store 1's sales" means sales of store 1's inventory, filter `payment` through the rental's inventory instead of through the customer.

Check a multi-table total before trusting it. Nothing flags an intersection as wrong, because it is what the policy says.

**Which writes a filtered table takes.** On PostgreSQL an UPDATE or DELETE of a filtered table is accepted with its own SET, WHERE and RETURNING, each column named by its table's name or alias alone, and changes only rows the filter admits. A filtered UPDATE or DELETE on PostgreSQL does not change a row that another transaction changes after it starts (it picks its rows as they stood when it started). One that joins other tables to it (`UPDATE ... FROM`, `DELETE ... USING`) is refused, so read other tables in a subquery in its WHERE or SET instead, and so is one that names a column with its schema or catalog (`public.claim.amount`) or a function with its schema (`pg_catalog.upper`). On every other engine, DuckDB and Oracle among them, an UPDATE or DELETE of a filtered table is refused; rows can still be added to it with a plain INSERT. An INSERT into a filtered table is accepted as a plain `INSERT ... VALUES` or `INSERT ... SELECT`. One that also updates or replaces rows already in the table, or skips the rows it would add where a row already holds the key, is refused there: `ON CONFLICT` (`DO UPDATE` or `DO NOTHING`), `INSERT OR REPLACE`, `INSERT OR IGNORE`, `INSERT IGNORE` and `ON DUPLICATE KEY UPDATE`; so is an INSERT carrying a hint anywhere in it, such as Oracle's `IGNORE_ROW_ON_DUPKEY_INDEX`. A table with no row filter takes them all. On any table, a write's RETURNING may not name a masked, denied or ungranted column, or the whole row.

**A view over a filtered table is refused.** mnemiq cannot apply a table's filter through a view's own SQL, so a query reading such a view is refused. The refusal names only the view. When the view reads exactly one filtered table, its SQL names that table as the policy does (case aside), and the caller holds it, the caller is told to query it directly.

**A filter naming nothing in the source refuses every read.** A key must name a table or view in mnemiq's snapshot of the source, so a real table whose profiling failed counts as unknown too; a misspelt key would otherwise drop its filter silently. An identity's roles merge into one policy, so the refusal covers everything that identity reads, including what its other roles grant. The key is reported at startup as well.

**A filter whose conversion can fail is refused.** A filter runs over every row of its table, including the rows it removes. So a conversion that fails on one hidden row fails every read of the table, and the database's error can quote that row's value. mnemiq refuses a filter holding any of these:

- an explicit conversion of a column: `CAST(region AS INTEGER)`, `TO_NUMBER(region)`, `TO_DATE(...)`. A cast is kept where the snapshot's column types show every value converts, such as an INTEGER cast to BIGINT. TO_NUMBER without its DEFAULT clause, and any TO_DATE, over a column are always refused;
- a DuckDB JSON function reading text, unless the snapshot types the column as JSON or the text comes from `TRY_CAST(value AS JSON)`, directly or through parentheses, `COALESCE`, `CASE` or `IF` whose every branch is one of those, NULL or a literal that is JSON (a constant on a branch is read only on the rows that take it, so it must be JSON itself); and `json_transform_strict` or `from_json_strict` over any column, since they fail on a well-formed value that does not fit the structure asked for, where `json_transform` and `from_json` give NULL;
- a comparison, or `NULLIF`, that converts a column the snapshot types as text to another type: a number, a date, a boolean, an interval, a list, a struct or a row, a scalar subquery of one SELECT whose one projection is a typed column, a constant, MIN, MAX, COUNT, SUM or AVG of one, or a `COALESCE`, `CASE`, `IF` or `NULLIF` of those, where a NULL or a text literal among the branches takes the others' type: `region = 7`, `region = (SELECT id FROM entitlement)`, `region = CASE WHEN id > 0 THEN 7 END`, in parentheses or not. A projection of any other shape, such as a set operation or a function the snapshot cannot type, is unknown and not refused;
- on DuckDB, a `COALESCE`, `CASE` or `IF` whose branches a row chooses between, where a branch is JSON and another is text or of a type mnemiq cannot tell (every other branch is converted to JSON on the rows that take it), or where a text literal stands beside a branch of another type and does not convert to the type DuckDB gives the branches: `CASE WHEN id = 1 THEN 7 ELSE 'north' END = 7` fails on every row that takes `'north'`. The branches' type is asked of DuckDB without running anything, for a column, a literal, a cast, arithmetic, a list, a struct, a nested branched value or a scalar subquery projecting one of those; a text literal beside a branch of any other shape, a function call or an aggregate, is refused as well, since the type it would be converted to cannot be told. Write such a literal as a cast, `CAST('7' AS DOUBLE)`, which is a typed branch and not a literal; a text column or cast among the branches keeps a literal as text. A text literal beside a list, struct or map branch is refused whatever it holds, since DuckDB's `TRY_CAST` to a container cannot say whether its elements convert; write it as a cast too. The same reading applies inside a list, a struct or a map (a UNION beside JSON is refused wherever it sits: DuckDB unifies two UNION types by the operator and the operand order, COALESCE and a list keeping the first operand's type and CASE and IF the last's, so the operator that keeps the text member runs and is refused all the same), on a branch, on either side of a comparison, or among the elements of one list (spelled `[...]`, `array_value`, `list_value` or `list_pack`), the keys or values of one map, or a list's element and the value a list search looks for (`list_contains`, `array_position`, `list_has_any`, `list_has_all`, `<@` and `@>`, and their spellings, and `contains` where its first argument is a list the snapshot types; a list-only search over a list the snapshot cannot type, such as one a function returns, is refused whatever it looks for, while `contains` over such a value is read as the string search it may be; and a map's key type and the key it is looked up by, `element_at`, `map_extract`, `map_extract_value`, `map_contains` or `map[key]`, a map literal subscripted at once included; a map-only lookup of a map the snapshot cannot type is refused). A container accessor that builds its value from its arguments (`map_keys`, `map_values`, `map_entries`, `map_from_entries`, `list_extract`, `list_element`, `struct_extract`, `struct_pack`, `row`, `list_slice`, `list_reverse`, `list_distinct`, `list_unique`, `list_sort`, `flatten` and their spellings) is typed as DuckDB types it, so its value is read like the container's; a value a function the snapshot does not type returns is unknown (`[attrs, region]` is a list of JSON, and region is parsed on every row); the text-literal rule applies to a branched value alone: `CASE WHEN id = 1 THEN [attrs] ELSE [region] END` and `[attrs] = [region]` convert `region` to JSON on the rows that take it, where `[id]` beside `[attrs]` is serialised; write `[TRY_CAST(region AS JSON)]`.

Write the form that gives NULL instead of failing. On DuckDB that is `TRY_CAST(value AS type)`, a JSON function reads from `TRY_CAST(value AS JSON)`, and `json_transform` or `from_json` stands in for its strict form. On Oracle it is `CAST(value AS type DEFAULT NULL ON CONVERSION ERROR)` with no format argument, or `TO_NUMBER(value DEFAULT NULL ON CONVERSION ERROR)`.

The check matches known spellings; it is not a proof. It does not catch an expression over a text column, such as `UPPER(region) > 0` or, on Oracle, `NVL(id, TRIM(region))`; a comparison with a column the snapshot records no type for; or an expression that fails on data without converting anything. Such a filter still fails every read when a row trips it, and the model sees only the error's class, never its text.

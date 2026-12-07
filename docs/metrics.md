# Metrics

A metric is a measure defined once: its formula, the table it is computed over, the row condition every use of it
applies, the column its time windows read, and the dimensions it may be broken down or filtered by. mnemiq reads
metrics from two places and tells them apart in every answer:

- **certified**: from Verity's certified records, laid at `mnemiq enrich` (see the certified records setting);
- **imported**: from an operator's metrics file, `MNEMIQ_METRICS_PATH`, also read at `mnemiq enrich`.

A metric is certified only when a certified record supplied it. Nothing in a metrics file can make a metric certified.

## The metrics file

One JSON file, in the open contract's own shapes (`schemas/mnemiq-contract.schema.json`):

```json
{
  "version": 1,
  "metrics": [
    {
      "id": "defect_rate",
      "label": "Defect rate",
      "status": "imported",
      "owner": "quality",
      "grain": "inspection",
      "measure": {"expr": "AVG(CASE WHEN grade_code <> 'G0' THEN 1.0 ELSE 0.0 END)", "source": "inspection"},
      "filter": "station_id IS NOT NULL",
      "time_dimension": "inspected_on",
      "compatible_dimensions": ["station"],
      "synonyms": ["defect share", "reject rate"],
      "unit": "%",
      "description": "Share of inspected units graded anything but G0"
    }
  ],
  "dimensions": [
    {"id": "station", "label": "Station", "source": "station", "expr": "station_name"}
  ],
  "relationships": [
    {"id": "inspection_station", "from": "inspection", "to": "station", "cardinality": "many_to_one",
     "join_keys": [{"left": "station_id", "right": "station_id"}]}
  ]
}
```

- `measure.expr` is an aggregate over `measure.source`, its base table, in the source's own SQL dialect. A conditional
  count is a `CASE` inside the aggregate; `FILTER (WHERE ...)` is not portable.
- `filter` is the metric's own row condition, applied as a `WHERE` on the base table every time the metric is used.
- `time_dimension` is a column of the base table: the one a question's time window applies to.
- `compatible_dimensions` names dimensions, from this file or the snapshot, that a question may filter or break the
  metric down by. A dimension on another table is reached through `relationships`, from the many side to the one side.
- `synonyms`, `unit` and `description` are what a question may call the metric and what it means.

## What `mnemiq enrich` refuses

The file is refused whole, and enrich stops before saving a snapshot, when:

- it cannot be read, or is not in the shape above (the message says where, never what a field held);
- an id appears twice in it, or names a metric, dimension or relationship the snapshot already holds, certified ones
  included: a file never replaces a definition;
- a metric's base table, a dimension's table or a relationship's table is not in the snapshot, or is spelled in
  another case than the snapshot spells it (the engine matches table ids exactly);
- an expression or a filter reads a column its table does not have, reads another table, holds a subquery, or does
  not parse in the source's dialect;
- a measure has no aggregate;
- a dimension's personal-data level is not one the engine knows;
- a time dimension is not a column of the base table;
- a compatible dimension is defined neither in the file nor in the snapshot;
- a relationship has no join keys, a key is not a column of its table, or its cardinality is not `many_to_one`,
  `one_to_one`, `one_to_many` or `many_to_many`.

A personal dimension from the file makes every column it reads require its clearance, as a certified one does, and
the writer's prompt lists the file's metrics and dimensions under their own headings, never as certified.

Under `mnemiq enrich --add` the file is laid once, over the merged snapshot, since a metric may read tables of an
earlier run. Changing the file takes effect at the next enrich.

## How a question uses a metric

With `metric_step` on in a mode ([settings.md](settings.md)), a question whose retrieved tables carry a metric the
identity may see goes first to the metric step: one short model call, given the question and the metrics with their
dimensions (and, where the engine holds them, each dimension's values), answers either that no metric fits or with a
request: the metrics, a time window, filters on their dimensions, a breakdown, and a top N.

The request is checked before any SQL is built. Every metric must be one offered; every dimension one each metric
declares; the metrics must share a base table, a filter and a time column; a grain applies only to time; a value must
be one the engine holds, where it holds any. The engine then builds the SQL itself: the metric's own expression and
filter over its base table, a join per step of each dimension's path (from the many side to the one side only), the
window on the time column against the source's own current date, and the decider decides it as it decides any SQL,
the identity's grants, row filters and column masks included. The same request gives the same SQL every time.

The answer names each metric it used and whether it is certified or imported. When no metric fits, the request is
declined, the SQL is refused in a way the writer could repair, the query fails, or the verifier declines the result,
the question takes the writer path exactly as it would without the step, and the answer says why (`metric_fallback`).
A refusal no rewrite fixes, such as a table the identity may not read, is the answer itself.

Some questions never reach the step. A follow-up, which reads its earlier turns, goes to the writer, which is given
them. A certified metric is offered only where Verity's record says it carries no access rules this engine cannot
enforce (`upstream_access_rules` false); a record from before that marker is not offered. Harvested values are offered
only where the identity may be shown them: never under a row filter on their table, nor where they are withheld.

With a control database (`MNEMIQ_CONTROL_DSN`), each replica serves metrics only from the snapshot the shared version
pointer publishes, and only from one whose version covers its metrics, as every snapshot enriched by this release or
later does. Until both hold, the snapshot it serves has no metrics: none is offered to the step or shown to the writer,
and questions are answered without them. That happens while a newly published snapshot has not reached a replica's
store yet, and, after an upgrade, until the snapshot is enriched again: `mnemiq enrich`, then `mnemiq build`. The log
says when metrics are withheld for a source, and why.

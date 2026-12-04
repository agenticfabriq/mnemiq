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
- a metric's base table, a dimension's table or a relationship's table is not in the snapshot;
- an expression or a filter reads a column its table does not have, reads another table, or does not parse in the
  source's dialect;
- a time dimension is not a column of the base table;
- a compatible dimension is defined neither in the file nor in the snapshot;
- a relationship has no join keys, or a key is not a column of its table.

Under `mnemiq enrich --add` the file is laid once, over the merged snapshot, since a metric may read tables of an
earlier run. Changing the file takes effect at the next enrich.

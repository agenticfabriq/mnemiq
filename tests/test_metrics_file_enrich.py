"""`mnemiq enrich` lays the operator's metrics file after the certified records, refuses the run when the file does not
resolve, and lays it again over the merged snapshot under --add, once."""

from __future__ import annotations

import json

from mnemiq.cli import _cmd_enrich
from mnemiq.semantic.measures import certified_metric_ids
from tests.test_enrich_add_cli import _latest, shop  # noqa: F401  (the fixture)


def _metrics_file(tmp_path, **metric) -> str:
    # `orders` has no date column; the time dimension only has to be one of its columns.
    doc = {"version": 1,
           "metrics": [{"id": "order_count", "label": "Orders", "status": "imported", "owner": "sales", "grain": "order",
                        "measure": {"expr": "COUNT(*)", "source": "orders"}, "time_dimension": "status",
                        "compatible_dimensions": ["region"], "filter": "status IS NOT NULL"} | metric],
           "dimensions": [{"id": "region", "label": "Region", "source": "customers", "expr": "region"}],
           "relationships": [{"id": "orders_customers_file", "from": "orders", "to": "customers",
                              "cardinality": "many_to_one",
                              "join_keys": [{"left": "customer_id", "right": "customer_id"}]}]}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_enrich_lays_the_metrics_file_as_imported(shop, tmp_path):  # noqa: F811
    _, settings, _ = shop
    configured = settings(["orders", "customers"]).model_copy(update={"metrics_path": _metrics_file(tmp_path)})
    assert _cmd_enrich(configured) == 0
    snap = _latest(configured)
    assert [m.id for m in snap.metrics] == ["order_count"] and certified_metric_ids(snap) == frozenset()
    assert "region" in {d.id for d in snap.dimensions}
    assert "orders_customers_file" in {r.id for r in snap.relationships}


def test_no_metrics_path_lays_nothing(shop):  # noqa: F811
    _, settings, _ = shop
    configured = settings(["orders", "customers"])
    assert configured.metrics_path is None and _cmd_enrich(configured) == 0
    assert _latest(configured).metrics == []


def test_a_refused_file_fails_the_run_naming_it(shop, tmp_path, capsys):  # noqa: F811
    _, settings, _ = shop
    configured = settings(["orders", "customers"]).model_copy(
        update={"metrics_path": _metrics_file(tmp_path, time_dimension="created_on")})
    assert _cmd_enrich(configured) == 1
    assert "metric 'order_count'" in capsys.readouterr().err


def test_an_unreadable_file_fails_the_run_before_profiling(shop, tmp_path, capsys):  # noqa: F811
    _, settings, runs = shop
    configured = settings(["orders"]).model_copy(update={"metrics_path": str(tmp_path / "missing.json")})
    assert _cmd_enrich(configured) == 1
    assert "cannot be read" in capsys.readouterr().err and runs == []


def test_enrich_add_keeps_one_copy_of_the_imported_metrics(shop, tmp_path):  # noqa: F811
    _, settings, _ = shop
    path = _metrics_file(tmp_path)
    assert _cmd_enrich(settings(["orders", "customers"]).model_copy(update={"metrics_path": path})) == 0
    added = settings(["product"]).model_copy(update={"metrics_path": path})
    assert _cmd_enrich(added, add=True) == 0
    snap = _latest(added)
    assert [m.id for m in snap.metrics] == ["order_count"]
    assert [r.id for r in snap.relationships].count("orders_customers_file") == 1

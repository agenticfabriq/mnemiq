"""A snapshot's version moves when its metrics do. A running replica swaps snapshots only when the version moves
(`reload_if_stale`), so a metric the version does not cover never reaches it: a changed formula or filter, a new
metric, and a certified metric whose `upstream_access_rules` has turned true, which the metric step must stop
offering. A snapshot with no metrics keeps the version it had."""

from __future__ import annotations

from mnemiq.enrichment.pipeline import content_version
from tests.metrics.conftest import METRICS, snapshot


def test_a_snapshot_without_metrics_keeps_its_version():
    # Pinned before metrics joined the version: every store without a metric keeps its version, and nothing reloads.
    assert content_version(snapshot(metrics=[], certified=())) == "28190a43d6ed"


def test_a_new_metric_moves_the_version():
    assert content_version(snapshot(metrics=METRICS[:1])) != content_version(snapshot(metrics=METRICS[:2]))
    assert content_version(snapshot(metrics=[], certified=())) != content_version(snapshot(metrics=METRICS[:1]))


def test_a_metric_turning_upstream_moves_the_version():
    offered = METRICS[0]
    assert offered.upstream_access_rules is False
    withheld = offered.model_copy(update={"upstream_access_rules": True})
    assert content_version(snapshot(metrics=[offered])) != content_version(snapshot(metrics=[withheld]))


def test_a_metrics_filter_moves_the_version():
    before = METRICS[0]
    after = before.model_copy(update={"filter": "station_id IS NOT NULL AND grade_code <> 'G9'"})
    assert content_version(snapshot(metrics=[before])) != content_version(snapshot(metrics=[after]))

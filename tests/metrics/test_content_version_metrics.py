"""A snapshot's version moves when its metrics do. A running replica swaps snapshots only when the version moves
(`reload_if_stale`), so a metric the version does not cover never reaches it: a changed formula or filter, a new
metric, and a certified metric whose `upstream_access_rules` has turned true, which the metric step must stop
offering. A snapshot with no metrics keeps the version it had."""

from __future__ import annotations

from mnemiq.enrichment.pipeline import content_version
from tests.metrics.conftest import METRICS, snapshot


def test_an_empty_metric_set_never_takes_a_legacy_version():
    # "28190a43d6ed" is what the earlier engine gave this snapshot with or without its metrics. A replica holding such a
    # row with metrics would load it back for an empty set published under the same key, withdrawn metrics included.
    empty = content_version(snapshot(metrics=[], certified=()))
    assert empty != "28190a43d6ed"
    assert empty != content_version(snapshot(metrics=METRICS[:1]))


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


def test_promoting_an_imported_metric_to_certified_moves_the_version():
    # The offer withholds a certified metric that no marker clears and offers an imported one: which a metric is
    # decides whether the step may use it. Re-certifying the same payload (another record version) does not move it.
    from mnemiq.contract.semantic import CertifiedRef

    count = METRICS[2]
    imported = snapshot(metrics=[count], certified=())
    certified = snapshot(metrics=[count], certified=("inspection_count",))
    assert content_version(imported) != content_version(certified)
    recertified = certified.model_copy(update={"certified_refs": [
        CertifiedRef(object_type="metric", object_id="inspection_count", version_hash="b" * 64)]})
    assert content_version(recertified) == content_version(certified)


def test_a_dimension_a_metric_reads_moves_the_version():
    from tests.metrics.conftest import DIMENSIONS

    regraded = [d.model_copy(update={"expr": "station_id"}) if d.id == "grade" else d for d in DIMENSIONS]
    assert content_version(snapshot()) != content_version(snapshot(dimensions=regraded))


def test_the_order_metrics_arrive_in_moves_the_version():
    # The step's prompt and the writer's list them in the order `select_metrics` keeps, the snapshot's: reversed, the
    # model is shown another prompt, so the version moves with the order.
    from mnemiq.generate.prompts import meaning_sections
    from tests.metrics.conftest import packet

    forward, backward = snapshot(metrics=METRICS), snapshot(metrics=list(reversed(METRICS)))
    assert meaning_sections(packet(forward)) != meaning_sections(packet(backward))
    assert content_version(forward) != content_version(backward)


def test_an_example_naming_a_table_another_way_moves_the_version():
    # The tables examples read join the names whose harvested values may be withheld (`snapshot_objects`), matched by
    # spelling there and case-insensitively where values are shown: a new spelling changes what may be shown.
    from mnemiq.contract.semantic import Example

    example = Example(question="q", sql="SELECT 1", tables=["INSPECTION"], object_id="inspection")
    assert content_version(snapshot()) != content_version(snapshot(examples=[example]))


def test_the_order_relationships_arrive_in_moves_the_version():
    # A join reads them in order: of two declarations it treats as one join, the first is the one whose columns the
    # SQL names, so the order can change the SQL, and the version must move with it.
    from mnemiq.contract.semantic import Relationship
    from mnemiq.metrics.joins import join_path
    from tests.metrics.conftest import RELATIONSHIPS

    upper, lower = (Relationship(id=f"inspection_station_{tag}", from_="inspection", to="station",
                                 cardinality="many_to_one", join_keys=[{"left": key, "right": "station_id"}])
                    for tag, key in (("upper", "STATION_ID"), ("lower", "station_id")))
    others = [r for r in RELATIONSHIPS if r.to != "station"]
    first, reversed_ = [*others, upper, lower], [*others, lower, upper]
    assert join_path("inspection", "station", first) != join_path("inspection", "station", reversed_)
    assert content_version(snapshot(relationships=first)) != content_version(snapshot(relationships=reversed_))



# The version covers the whole snapshot but its bookkeeping (`VERSION_BOOKKEEPING`). Each case below is an input a
# review found outside the earlier list of what it covered.


def test_tightening_what_a_table_fact_depends_on_moves_the_version():
    # A fact line reaches only an identity that may see every column it reads (`reads`).
    from mnemiq.contract.semantic import TableFacts

    def facts(reads):
        return snapshot(table_facts=[TableFacts(object_id="inspection", grain="one row per inspection",
                                                reads={"grain": reads})])

    assert content_version(facts(["inspection.grade_code"])) != content_version(facts(["inspection.inspector"]))


def test_an_examples_tables_move_the_version():
    # A starter is withheld from whoever may not read every table its example reads.
    from mnemiq.contract.semantic import Example

    def starter(tables):
        return snapshot(examples=[Example(question="How many lots?", sql="SELECT 1", tables=tables,
                                          object_id="lot")])

    assert content_version(starter(["lot"])) != content_version(starter(["lot", "station"]))


def test_withdrawing_a_dimension_no_metric_reads_moves_the_version():
    from tests.metrics.conftest import DIMENSIONS

    unread = [d for d in DIMENSIONS if all(d.id not in m.compatible_dimensions for m in METRICS)]
    assert unread, "the fixture holds a dimension no metric reads"
    kept = [d for d in DIMENSIONS if d.id != unread[0].id]
    assert content_version(snapshot()) != content_version(snapshot(dimensions=kept))


def test_certifying_a_dimension_moves_the_version_and_recertifying_it_does_not():
    from mnemiq.contract.semantic import CertifiedRef

    base = snapshot()
    refs = [*base.certified_refs, CertifiedRef(object_type="dimension", object_id="station", version_hash="c" * 64)]
    certified = base.model_copy(update={"certified_refs": refs})
    assert content_version(base) != content_version(certified)
    again = [*base.certified_refs, CertifiedRef(object_type="dimension", object_id="station", version_hash="d" * 64)]
    assert content_version(certified) == content_version(base.model_copy(update={"certified_refs": again}))


def test_bookkeeping_moves_no_version():
    from mnemiq.contract.semantic import Job

    base = snapshot()
    later = base.model_copy(update={"created_at": "2027-01-01T00:00:00Z", "version": "anything",
                                    "jobs": [Job(id="profile:lot", source_id="plant", kind="profile:table",
                                                 status="done", attempts=3)]})
    assert content_version(base) == content_version(later)


def test_only_the_named_bookkeeping_is_left_out():
    # Everything else a snapshot holds is hashed. Leaving another field out is a decision this test makes you state.
    from mnemiq.contract import Snapshot
    from mnemiq.enrichment.pipeline import VERSION_BOOKKEEPING

    assert VERSION_BOOKKEEPING == {"version", "version_scheme", "created_at", "jobs", "certified_refs"}
    assert VERSION_BOOKKEEPING < set(Snapshot.model_fields)


def test_every_view_discovery_and_partition_job_is_in_the_version():
    # Their readers judge every such job (`inventory_for`, `partitions_profiled`), so a second one can change what they
    # decide: a view refused, the fan-out guard on.
    from mnemiq.contract.semantic import Job
    from mnemiq.sql.fanout_check import partitions_profiled
    from mnemiq.sql.views import inventory_for

    def jobs(job_id, *statuses):
        return snapshot(jobs=[Job(id=job_id, source_id="plant", kind=job_id, status=s) for s in statuses])

    found, then_failed = jobs("discover:views", "done"), jobs("discover:views", "done", "failed")
    assert inventory_for(found).available != inventory_for(then_failed).available
    assert content_version(found) != content_version(then_failed)
    failed, then_done = jobs("profile:partitions", "failed"), jobs("profile:partitions", "failed", "done")
    assert partitions_profiled(failed) != partitions_profiled(then_done)
    assert content_version(failed) != content_version(then_done)


def test_the_order_measures_arrive_in_changes_neither_the_card_nor_the_version():
    # The version hashes a dict by its keys, so the card lists measures by name: one version, one prompt.
    from mnemiq.contract.semantic import TableFacts
    from mnemiq.semantic.cards import render_facts_block

    forward = TableFacts(object_id="lot", canonical_measures={"total": "SUM(qty)", "mean": "AVG(qty)"})
    backward = TableFacts(object_id="lot", canonical_measures={"mean": "AVG(qty)", "total": "SUM(qty)"})
    assert render_facts_block(forward) == render_facts_block(backward)
    assert content_version(snapshot(table_facts=[forward])) == content_version(snapshot(table_facts=[backward]))

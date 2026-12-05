"""A dashboard's measures, reviewed and changed by an editor of the dashboard: listed with each value computed now as
the person asking and kept nowhere, edited on every copy that still matches, removed with their charts after the
person saw which, and saved to their dataset. Every change asks first whether the person edits each chart (and, to
save, the dataset), so one refusal changes nothing; a chart changed by hand, or one whose settings cannot be read
whole, is named and left as it is.

Every test builds its dashboard with the real builder against `FakeSuperset` and `World` (`tests/superset_build_world.py`),
then acts on it as one person or another through the real client and adapter.
"""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from mnemiq.authz.grants import GrantSet
from mnemiq.config import Settings
from mnemiq.contract import Column
from mnemiq.superset.adapter import SupersetSqlAdapter
from mnemiq.superset.builder import next_step, start_build
from mnemiq.superset.chart_check import ChartStatus
from mnemiq.superset.charts import Family, SavedRef, WrittenRef
from mnemiq.superset.client import DelegatedToken, SupersetMcp
from mnemiq.superset.measure_actions import (
    VIRTUAL_NO_VALUE,
    ActionRefused,
    Asking,
    ChartsChanged,
    EditorsOf,
    edit_measure,
    list_measures,
    remove_measure,
    save_measure,
)
from mnemiq.superset.measure_actions import ValueBasis
from mnemiq.superset.measures import MeasureKind
from mnemiq.superset.planner import BuildPlan, PlannedDataset
from tests.superset_build_world import (
    DATABASE_ID,
    GRANTS,
    POLICY_DATASET,
    SCHEMA,
    SNAPSHOT,
    TOKEN,
    Clock,
    Hook,
    MemoryBuildStore,
    World,
)
from tests.superset_fake import FakeSuperset
from tests.superset_shared import BY_REGION, POLICIES, _chart

TENANT = "tenant-a"
PRINCIPAL = "superset:builder"
SETTINGS = Settings(guard_fanout=False, superset_currency="USD")

BY_STATUS = _chart("policies_by_status", Family.BAR, "Policies by status", POLICY_DATASET, (WrittenRef(POLICIES),),
                   dimensions=("status",))
BY_CHANNEL = _chart("policies_by_channel", Family.PIE, "Policies by channel", POLICY_DATASET, (WrittenRef(POLICIES),),
                    dimensions=("channel",))
THREE_OF_POLICIES = BuildPlan(charts=(BY_REGION, BY_STATUS, BY_CHANNEL), measures=(POLICIES,))

CLAIMED = dataclasses.replace(POLICIES, name="claimed", label="Claimed", expression="SUM(amount)",
                              kind=MeasureKind.CURRENCY, dataset_id=-1, currency="USD")
CLAIM_DATASET = PlannedDataset(key="dataset_1", placeholder=-1, table="claim", table_name="claim")
CLAIMED_KPI = _chart("claimed_kpi", Family.BIG_NUMBER, "Claimed", -1, (WrittenRef(CLAIMED),))
CLAIMED_BY_REGION = _chart("claimed_by_region", Family.TABLE, "Claimed by region", -1, (WrittenRef(CLAIMED),),
                           dimensions=("claim_region",))
CLAIMS = BuildPlan(charts=(CLAIMED_KPI, CLAIMED_BY_REGION), measures=(CLAIMED,), datasets=(CLAIM_DATASET,))


@pytest.fixture
def fake():
    with FakeSuperset() as served:
        yield served


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(clock) -> MemoryBuildStore:
    return MemoryBuildStore(clock)


@pytest.fixture
def world(fake, clock) -> World:
    return World(fake, clock)


def _adapter(fake, token: str = TOKEN) -> SupersetSqlAdapter:
    return SupersetSqlAdapter(SupersetMcp(fake.url, DelegatedToken(token), timeout_s=10.0), database_id=DATABASE_ID,
                              schema=SCHEMA)


def _built(fake, store, plan: BuildPlan) -> dict:
    """The plan built to the end as the builder: each planned chart's id by its key, and the dashboard's id. The plan
    stands for one the plan check returned (`BuildPlan.measures_decided`), so its measures are sent as it holds them:
    a test's measure as written stands for one a build kept before builds sent measures as decided."""
    state = start_build(store, tenant=TENANT, principal=PRINCIPAL, goal="a goal",
                        plan=dataclasses.replace(plan, measures_decided=True))
    for _ in range(20):
        adapter = _adapter(fake)
        build = store.load_build(TENANT, state.build_id, PRINCIPAL)
        state = next_step(build, client=adapter.client, adapter=adapter, store=store, snapshot=SNAPSHOT,
                          grants=GRANTS, settings=SETTINGS)
        if state.status != "building":
            break
    assert state.status == "done", state
    ids = {step.key: step.object_id for step in state.steps if step.kind in ("chart", "dataset")}
    return {**ids, "dashboard": state.dashboard_id}


def _asking(fake, store, dashboard_id: int, token: str = TOKEN) -> Asking:
    return Asking(adapter=_adapter(fake, token), store=store, tenant=TENANT, principal=PRINCIPAL,
                  dashboard_id=dashboard_id, snapshot=SNAPSHOT, grants=GRANTS, settings=SETTINGS)


def _kept(store, dashboard_id: int) -> dict:
    return {row.measure.name: row for row in store.measures_for(TENANT, dashboard_id)}


def _metric(world, chart_id: int):
    params = world.charts[chart_id]["params"]
    return params["metric"] if "metric" in params and not params.get("metrics") else params["metrics"][0]


def _placed(world, dashboard_id: int) -> set[int]:
    layout = json.loads(world.dashboards[dashboard_id]["position_json"])
    return {node["meta"]["chartId"] for node in layout.values() if isinstance(node, dict)
            and node.get("type") == "CHART"}


def _tools(fake, since: int = 0) -> list[str]:
    return [call.tool.rsplit(".", 1)[-1] for call in fake.calls[since:]]


# --- the list


def test_values_are_computed_per_caller_never_stored(fake, world, store):
    """Two people with different row rules list the same dashboard's measure and get two values, each as Superset
    lets that person read; the store holds neither, before or after."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.user_rules = {"west": "region = 'west'", "east": "region = 'east'"}
    before = store.measures_for(TENANT, built["dashboard"])
    [west] = list_measures(_asking(fake, store, built["dashboard"], "tok-west"))
    [east] = list_measures(_asking(fake, store, built["dashboard"], "tok-east"))
    assert (west.value, east.value) == (2.0, 3.0), (west, east)
    assert west.measure == east.measure and west.value_note is None
    assert (west.value_basis, west.value_chart_id) == (ValueBasis.READABLE_ROWS, None)
    assert store.measures_for(TENANT, built["dashboard"]) == before
    assert "2.0" not in json.dumps([dataclasses.asdict(row) for row in before], default=str)
    [shown] = list_measures(_asking(fake, store, built["dashboard"]))
    assert [(chart.chart_id, chart.title, chart.check) for chart in shown.charts] == [
        (built["policies_by_region"], "Policies by region", ChartStatus.CHECKED),
        (built["policies_by_status"], "Policies by status", ChartStatus.CHECKED),
        (built["policies_by_channel"], "Policies by channel", ChartStatus.CHECKED)]


def test_virtual_measure_value_comes_through_the_chart(fake, world, store):
    """On a virtual dataset, the value is what Superset's chart of it shows as one number, read as the person, and
    mnemiq runs no statement of its own for it; with no such chart there is no value, and the note says why."""
    built = _built(fake, store, CLAIMS)
    made = built["dataset_1"]
    world.datasets[made]["sql"] = 'SELECT * FROM "claim"'
    since = len(fake.calls)
    [claimed] = list_measures(_asking(fake, store, built["dashboard"]))
    assert claimed.value == 1125.0 and claimed.value_note is None, claimed
    assert (claimed.value_basis, claimed.value_chart_id) == (ValueBasis.CHART, built["claimed_kpi"])
    assert "execute_sql" not in _tools(fake, since) and "get_chart_data" in _tools(fake, since)
    world.charts[built["claimed_kpi"]]["params"]["metric"]["label"] = "Claimed, by hand"
    [claimed] = list_measures(_asking(fake, store, built["dashboard"]))
    assert claimed.value is None and claimed.value_note == VIRTUAL_NO_VALUE
    assert (claimed.value_basis, claimed.value_chart_id) == (None, None)


def test_a_saved_metric_value_covers_the_readable_rows(fake, world, store):
    """A saved metric's value on a virtual dataset is Superset's query of the dataset, under no chart's filters: it
    covers every row the person can read. When Superset answers no value, nothing is said of what it covers."""
    built = _built(fake, store, CLAIMS)
    made = built["dataset_1"]
    world.datasets[made]["editors"].append("builder")
    save_measure(_asking(fake, store, built["dashboard"]), "claimed")
    assert _kept(store, built["dashboard"])["claimed"].saved_metric == "claimed"
    world.datasets[made]["sql"] = 'SELECT * FROM "claim"'
    fake.reply("query_dataset", lambda request, authorization: {"data": [{"claimed": 1125.0}]})
    [claimed] = list_measures(_asking(fake, store, built["dashboard"]))
    assert claimed.value == 1125.0, claimed
    assert (claimed.value_basis, claimed.value_chart_id) == (ValueBasis.READABLE_ROWS, None)

    def refused(request, authorization):
        raise RuntimeError("Superset refused the query")

    fake.reply("query_dataset", refused)
    [claimed] = list_measures(_asking(fake, store, built["dashboard"]))
    assert claimed.value is None and claimed.value_note, claimed
    assert (claimed.value_basis, claimed.value_chart_id) == (None, None)


def test_no_value_has_no_basis(fake, world, store):
    """A physical dataset in another schema than mnemiq answers from has no value, and so nothing is said of what
    a value would cover."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.datasets[POLICY_DATASET]["schema"] = "elsewhere"
    [policies] = list_measures(_asking(fake, store, built["dashboard"]))
    assert policies.value is None and "another database or schema" in policies.value_note, policies
    assert (policies.value_basis, policies.value_chart_id) == (None, None)


def test_chart_removed_by_hand_drops_out_of_the_list(fake, world, store):
    """A chart someone took off the dashboard is no longer one of the measure's charts in the list."""
    built = _built(fake, store, THREE_OF_POLICIES)
    dashboard = world.dashboards[built["dashboard"]]
    layout = json.loads(dashboard["position_json"])
    gone = built["policies_by_status"]
    dashboard["position_json"] = json.dumps({key: node for key, node in layout.items() if not (
        isinstance(node, dict) and node.get("type") == "CHART" and node["meta"]["chartId"] == gone)})
    [shown] = list_measures(_asking(fake, store, built["dashboard"]))
    assert [chart.chart_id for chart in shown.charts] == [built["policies_by_region"], built["policies_by_channel"]]


# --- edit


def test_edit_leaves_hand_changed_copies(fake, world, store):
    """Edit writes the new definition into every copy that still matches and checks those charts again; a copy
    changed by hand is left as it is and named. The dashboard keeps the new definition."""
    built = _built(fake, store, THREE_OF_POLICIES)
    by_hand = built["policies_by_status"]
    world.charts[by_hand]["params"]["metrics"][0]["sqlExpression"] = "COUNT(*)"
    result = edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies",
                          expression="COUNT(DISTINCT policy_id)", kind=MeasureKind.COUNT, currency=None,
                          description="Distinct policies")
    assert result.changed == (built["policies_by_region"], built["policies_by_channel"])
    assert result.left_by_hand == (by_hand,) and not result.not_editor and not result.could_not_read
    assert _metric(world, built["policies_by_region"])["sqlExpression"] == "COUNT(DISTINCT policy_id)"
    assert _metric(world, built["policies_by_channel"])["sqlExpression"] == "COUNT(DISTINCT policy_id)"
    assert _metric(world, by_hand)["sqlExpression"] == "COUNT(*)"
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.measure.expression == "COUNT(DISTINCT policy_id)" and kept.measure.description == "Distinct policies"
    assert kept.check_status[built["policies_by_region"]] is ChartStatus.CHECKED
    assert "left as changed by hand" in result.message


def test_non_editor_edit_changes_nothing(fake, world, store):
    """One chart the person does not edit: no copy changes anywhere, and that chart's editors are named."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.charts[built["policies_by_channel"]]["editors"] = ["someone"]
    before = {chart_id: json.dumps(world.charts[chart_id]["params"], sort_keys=True) for chart_id in world.charts}
    kept = _kept(store, built["dashboard"])["policies"]
    result = edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies",
                          expression="COUNT(DISTINCT policy_id)", kind=MeasureKind.COUNT, currency=None,
                          description="")
    assert result.changed == () and result.not_editor == (EditorsOf(editors=("someone",),
                                                                    chart_id=built["policies_by_channel"],
                                                                    dataset_id=POLICY_DATASET),)
    assert {c: json.dumps(world.charts[c]["params"], sort_keys=True) for c in world.charts} == before
    assert _kept(store, built["dashboard"])["policies"] == kept
    assert "patch_chart" not in _tools(fake)


def test_stubbed_chart_is_named_not_edited(fake, world, store):
    """A chart whose settings Superset sends cut is named and left as it is; the others are edited."""
    built = _built(fake, store, THREE_OF_POLICIES)
    stubbed = built["policies_by_status"]

    def cut(request, answer, _world):
        if request.get("identifier") == stubbed and isinstance(answer.get("form_data"), dict):
            return {**answer, "form_data": {"_truncated": True}}
        return None

    world.hooks["get_chart_info"] = Hook(after=cut)
    result = edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies",
                          expression="COUNT(DISTINCT policy_id)", kind=MeasureKind.COUNT, currency=None,
                          description="")
    assert stubbed in result.could_not_read and stubbed not in result.changed
    assert _metric(world, stubbed)["sqlExpression"] == "COUNT(policy_id)"
    assert set(result.changed) == {built["policies_by_region"], built["policies_by_channel"]}


def test_an_edit_the_deciders_refuse_changes_nothing(fake, world, store):
    """A new definition that does not aggregate is refused before any chart is read for editors or written."""
    built = _built(fake, store, THREE_OF_POLICIES)
    since = len(fake.calls)
    with pytest.raises(ActionRefused, match="refused"):
        edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies", expression="policy_id",
                     kind=MeasureKind.COUNT, currency=None, description="")
    assert "patch_chart" not in _tools(fake) and "editors_of" not in _tools(fake, since)


def test_an_edit_of_the_kind_rewrites_the_charts_format(fake, world, store):
    """A kind changed to currency gives each chart the currency's format and its currency."""
    built = _built(fake, store, THREE_OF_POLICIES)
    edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies", expression="SUM(premium)",
                 kind=MeasureKind.CURRENCY, currency="USD", description="")
    params = world.charts[built["policies_by_region"]]["params"]
    assert params["y_axis_format"] == ",.2f" and params["currency_format"] == {"symbol": "USD",
                                                                                "symbolPosition": "prefix"}
    assert world.charts[built["policies_by_channel"]]["params"]["number_format"] == ",.2f"


# A definition whose subquery the deciders qualify: as written, and as they decide it over policy's dataset.
REGIONAL_CLAIMS = "MAX((SELECT COUNT(claim_id) FROM claim WHERE claim_region = region))"
REGIONAL_CLAIMS_DECIDED = 'MAX((SELECT COUNT(claim.claim_id) FROM claim WHERE claim.claim_region = "policy".region))'


def test_an_edit_is_written_into_the_charts_as_the_deciders_decided_it(fake, world, store):
    """The new definition goes into every copy, and into the measure the dashboard keeps, as the deciders decided it:
    each name its subquery reads qualified by the source they read it from, so what Superset runs is what was
    checked."""
    built = _built(fake, store, THREE_OF_POLICIES)
    result = edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies",
                          expression=REGIONAL_CLAIMS, kind=MeasureKind.COUNT, currency=None, description="")
    charts = (built["policies_by_region"], built["policies_by_status"], built["policies_by_channel"])
    assert result.changed == charts, result
    for chart_id in charts:
        assert _metric(world, chart_id)["sqlExpression"] == REGIONAL_CLAIMS_DECIDED
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.measure.expression == REGIONAL_CLAIMS_DECIDED
    assert kept.check_status == {chart_id: ChartStatus.CHECKED for chart_id in charts}


def test_save_saves_the_measure_as_the_deciders_decide_it(fake, world, store):
    """Save decides the measure as the person saving it and saves that text: a measure the dashboard keeps as it was
    written (a subquery's names bare, as a build before this one kept it) becomes a saved metric each of whose names
    is qualified by the source it is read from, and every copy switches to it."""
    written = dataclasses.replace(POLICIES, expression=REGIONAL_CLAIMS)
    built = _built(fake, store, BuildPlan(charts=(dataclasses.replace(BY_REGION, measures=(WrittenRef(written),)),),
                                          measures=(written,)))
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    [saved] = [m for m in world.datasets[POLICY_DATASET]["metrics"] if m["metric_name"] == "policies"]
    assert saved["expression"] == REGIONAL_CLAIMS_DECIDED
    region = built["policies_by_region"]
    assert result.changed == (region,) and _metric(world, region) == "policies"
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.measure.expression == REGIONAL_CLAIMS_DECIDED and kept.saved_metric == "policies"


def _leave_out(world, chart_id: int) -> str:
    [condition] = [item["sqlExpression"] for item in world.charts[chart_id]["params"].get("adhoc_filters") or []
                   if item.get("clause") == "HAVING"]
    return condition


def test_save_writes_the_decided_text_into_each_switched_charts_leave_out_condition(fake, world, store):
    """A chart made with a row limit leaves out the groups its measure has no value for, by a HAVING condition of the
    measure's own text. Saving a measure kept as written switches each copy to the saved metric and makes that
    condition the saved metric's text too, so no condition runs a text the deciders did not approve. A chart that kept
    changing is switched by the save asked again, which finds it by the definition still kept; once every copy is
    switched, the dashboard keeps the measure as saved."""
    written = dataclasses.replace(POLICIES, expression=REGIONAL_CLAIMS)
    charts = tuple(dataclasses.replace(chart, measures=(WrittenRef(written),), row_limit=5)
                   for chart in (BY_REGION, BY_STATUS))
    built = _built(fake, store, BuildPlan(charts=charts, measures=(written,)))
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    first, restless = built["policies_by_region"], built["policies_by_status"]
    assert _leave_out(world, first) == f"({REGIONAL_CLAIMS}) IS NOT NULL"

    def hand_edit(request, _world):
        if request.get("chart_id") == restless:
            world.charts[restless]["changed_on"] = world._stamp()

    world.hooks["patch_chart"] = Hook(before=hand_edit)
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert result.changed == (first,) and result.could_not_read == (restless,), result
    assert _metric(world, first) == "policies"
    assert _leave_out(world, first) == f"({REGIONAL_CLAIMS_DECIDED}) IS NOT NULL"
    assert _kept(store, built["dashboard"])["policies"].measure.expression == REGIONAL_CLAIMS
    del world.hooks["patch_chart"]
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert result.changed == (restless,), result
    assert _metric(world, restless) == "policies"
    assert _leave_out(world, restless) == f"({REGIONAL_CLAIMS_DECIDED}) IS NOT NULL"
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.measure.expression == REGIONAL_CLAIMS_DECIDED and kept.saved_metric == "policies"


def test_a_save_the_deciders_refuse_saves_nothing(fake, world, store):
    """A measure the deciders refuse as the person saving it (here a table they may not read) is not saved, and no
    chart is switched: Superset is sent no text mnemiq did not approve."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    metrics = [dict(m) for m in world.datasets[POLICY_DATASET]["metrics"]]
    asking = dataclasses.replace(_asking(fake, store, built["dashboard"]), grants=GrantSet(frozenset({"claim"})))
    with pytest.raises(ActionRefused, match="unauthorized_table"):
        save_measure(asking, "policies")
    assert world.datasets[POLICY_DATASET]["metrics"] == metrics
    assert "patch_chart" not in _tools(fake) and "add_saved_metric" not in _tools(fake)
    assert _kept(store, built["dashboard"])["policies"].saved_metric is None


def _two_ranked_charts(fake, store, world) -> tuple[dict, int, int]:
    """Two bar charts of the measure kept as written (a subquery's names bare), each with a row limit, so each leaves
    out the groups the measure has no value for; the builder edits the dataset."""
    written = dataclasses.replace(POLICIES, expression=REGIONAL_CLAIMS)
    charts = tuple(dataclasses.replace(chart, measures=(WrittenRef(written),), row_limit=5)
                   for chart in (BY_REGION, BY_STATUS))
    built = _built(fake, store, BuildPlan(charts=charts, measures=(written,)))
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    return built, built["policies_by_region"], built["policies_by_status"]


def test_a_save_asked_again_switches_nothing_when_the_deciders_now_decide_otherwise(fake, world, store):
    """Asked again after a chart kept changing, a save decides the measure again; where the snapshot changed so that it
    now decides another text than the metric it saved (here a column the subquery's own table came to have, which a
    bare name there then reads), it is refused and switches nothing: no chart, condition or kept definition takes a
    text other than the saved metric's."""
    built, first, restless = _two_ranked_charts(fake, store, world)

    def hand_edit(request, _world):
        if request.get("chart_id") == restless:
            world.charts[restless]["changed_on"] = world._stamp()

    world.hooks["patch_chart"] = Hook(before=hand_edit)
    save_measure(_asking(fake, store, built["dashboard"]), "policies")
    del world.hooks["patch_chart"]
    before = json.dumps(world.charts[restless]["params"], sort_keys=True)
    drifted = SNAPSHOT.model_copy(update={"columns": [
        *SNAPSHOT.columns, Column(id="claim.region", object_id="claim", name="region", data_type="VARCHAR")]})
    asking = dataclasses.replace(_asking(fake, store, built["dashboard"]), snapshot=drifted)
    with pytest.raises(ActionRefused, match="another definition"):
        save_measure(asking, "policies")
    assert json.dumps(world.charts[restless]["params"], sort_keys=True) == before
    [saved] = [m for m in world.datasets[POLICY_DATASET]["metrics"] if m["metric_name"] == "policies"]
    assert saved["expression"] == REGIONAL_CLAIMS_DECIDED
    assert _kept(store, built["dashboard"])["policies"].measure.expression == REGIONAL_CLAIMS


@pytest.mark.parametrize("key", ["timeseries_limit_metric", "series_limit_metric"])
def test_save_switches_the_copy_a_chart_ranks_its_groups_by(fake, world, store, key):
    """A copy of the measure a chart ranks its groups by is switched to the saved metric with the copy it shows, so the
    chart never ranks by a text the saved metric is not. Left behind alone (here put back by hand after a save), it is
    still a copy, and a save asked again switches it."""
    built, first, _ = _two_ranked_charts(fake, store, world)
    world.charts[first]["params"][key] = copy.deepcopy(_metric(world, first))
    save_measure(_asking(fake, store, built["dashboard"]), "policies")
    params = world.charts[first]["params"]
    assert _metric(world, first) == "policies" and params[key] == "policies"
    params[key] = {"expressionType": "SQL", "sqlExpression": REGIONAL_CLAIMS_DECIDED, "label": "Policies",
                   "hasCustomLabel": True}
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert first in result.changed and world.charts[first]["params"][key] == "policies", result


# A count ending its range on a bare date against `policy.issued`, a timestamp: as written, and as the deciders read it,
# the whole day. Two policies were written by the end of 2026-01-19, one of them that afternoon.
EARLY = "COUNT(CASE WHEN issued <= '2026-01-19' THEN 1 END)"
EARLY_DECIDED = "COUNT(CASE WHEN issued < '2026-01-20' THEN 1 END)"


def test_an_edit_to_a_bare_date_bound_is_written_bounding_the_whole_day(fake, world, store):
    """An edit to a definition ending on a bare date writes it as the deciders read it into every copy and its leave-out
    condition, and keeps it so: each chart then counts the whole day, as mnemiq's value check and listed value do."""
    built, first, second = _two_ranked_charts(fake, store, world)
    result = edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies", expression=EARLY,
                          kind=MeasureKind.COUNT, currency=None, description="")
    assert result.changed == (first, second), result
    for chart_id in (first, second):
        assert _metric(world, chart_id)["sqlExpression"] == EARLY_DECIDED
        assert _leave_out(world, chart_id) == f"({EARLY_DECIDED}) IS NOT NULL"
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.measure.expression == EARLY_DECIDED
    assert kept.check_status == {first: ChartStatus.CHECKED, second: ChartStatus.CHECKED}
    [listed] = list_measures(_asking(fake, store, built["dashboard"]))
    assert listed.value == 2.0, listed


def test_save_of_a_bare_date_bound_saves_it_bounding_the_whole_day(fake, world, store):
    """A measure kept as written with a bare-date bound is saved as the deciders read it, and each switched chart's
    leave-out condition and the kept definition become that text."""
    written = dataclasses.replace(POLICIES, expression=EARLY)
    charts = tuple(dataclasses.replace(chart, measures=(WrittenRef(written),), row_limit=5)
                   for chart in (BY_REGION, BY_STATUS))
    built = _built(fake, store, BuildPlan(charts=charts, measures=(written,)))
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    save_measure(_asking(fake, store, built["dashboard"]), "policies")
    [saved] = [m for m in world.datasets[POLICY_DATASET]["metrics"] if m["metric_name"] == "policies"]
    assert saved["expression"] == EARLY_DECIDED
    for chart_id in (built["policies_by_region"], built["policies_by_status"]):
        assert _metric(world, chart_id) == "policies"
        assert _leave_out(world, chart_id) == f"({EARLY_DECIDED}) IS NOT NULL"
    assert _kept(store, built["dashboard"])["policies"].measure.expression == EARLY_DECIDED


@pytest.mark.parametrize("key", ["timeseries_limit_metric", "series_limit_metric"])
def test_an_edit_writes_the_decided_text_into_the_copy_a_chart_ranks_its_groups_by(fake, world, store, key):
    """A copy of the measure a chart ranks its groups by is edited with the copy it shows, to the text the deciders
    decided, so the chart never ranks by a text they did not check."""
    built, first, _ = _two_ranked_charts(fake, store, world)
    world.charts[first]["params"][key] = copy.deepcopy(_metric(world, first))
    edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies", expression=EARLY,
                 kind=MeasureKind.COUNT, currency=None, description="")
    assert world.charts[first]["params"][key]["sqlExpression"] == EARLY_DECIDED


def test_save_of_a_measure_that_is_another_saved_metric_is_refused(fake, world, store):
    """A chart a build made on a saved metric it reused keeps that metric as a measure of the dashboard; saving it is
    refused, since it is a saved metric already, and nothing is switched to a metric of its dashboard name."""
    total = _chart("total_kpi", Family.BIG_NUMBER, "Total premium", POLICY_DATASET,
                   (SavedRef("total_premium", MeasureKind.CURRENCY),))
    built = _built(fake, store, BuildPlan(charts=(total,), measures=()))
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    [name] = _kept(store, built["dashboard"])
    since = len(fake.calls)
    with pytest.raises(ActionRefused, match="saved metric 'total_premium' of its dataset already"):
        save_measure(_asking(fake, store, built["dashboard"]), name)
    assert not {"patch_chart", "add_saved_metric"} & set(_tools(fake, since))
    assert _kept(store, built["dashboard"])[name].saved_metric == "total_premium"
    assert _metric(world, built["total_kpi"]) == "total_premium"


def test_save_writes_the_leave_out_condition_from_the_metric_as_superset_holds_it(fake, world, store):
    """Where the dataset already holds the measure's saved metric in another spelling of the decided text (a save whose
    answer was lost, written back by Superset), the switched charts' leave-out conditions, and the kept definition, are
    that text as Superset holds it, so the condition says what the metric it ranks by says."""
    built, first, second = _two_ranked_charts(fake, store, world)
    held = REGIONAL_CLAIMS_DECIDED.replace("MAX(", "max(").replace("COUNT(", "count(").replace("SELECT", "select")
    world.datasets[POLICY_DATASET]["metrics"].append(
        {"metric_name": "policies", "expression": held, "verbose_name": "Policies", "d3format": ",d", "currency": None,
         "certified_by": None, "certification_details": None, "warning_text": None, "description": None})
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert result.changed == (first, second), result
    for chart_id in (first, second):
        assert _leave_out(world, chart_id) == f"({held}) IS NOT NULL"
    assert _kept(store, built["dashboard"])["policies"].measure.expression == held


def test_save_keeps_the_measure_as_written_while_a_chart_of_it_is_off_the_layout(fake, world, store):
    """A chart the measure is kept on that someone took off the dashboard is not read, so it may still hold a copy as
    written: the save switches the charts the dashboard places, and the dashboard keeps the definition it had, so a
    save asked again once the chart is back finds its copy."""
    built, first, off = _two_ranked_charts(fake, store, world)
    dashboard = world.dashboards[built["dashboard"]]
    layout = json.loads(dashboard["position_json"])
    dashboard["position_json"] = json.dumps({key: node for key, node in layout.items() if not (
        isinstance(node, dict) and node.get("type") == "CHART" and node["meta"]["chartId"] == off)})
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert result.changed == (first,), result
    assert _metric(world, off)["sqlExpression"] == REGIONAL_CLAIMS
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.measure.expression == REGIONAL_CLAIMS and kept.saved_metric == "policies"


# --- remove


def test_remove_deletes_exactly_the_measures_charts(fake, world, store):
    """Remove moves the measure's charts to the trash and off the layout, and forgets the measure; nothing else."""
    built = _built(fake, store, THREE_OF_POLICIES)
    others = set(world.charts) - {built[key] for key in ("policies_by_region", "policies_by_status",
                                                         "policies_by_channel")}
    charts = (built["policies_by_region"], built["policies_by_status"], built["policies_by_channel"])
    result = remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=charts)
    assert result.changed == charts and not result.not_editor and not result.blocked_by_report
    assert set(world.trashed) == set(charts) and set(world.charts) == others
    assert _placed(world, built["dashboard"]) == set()
    assert "policies" not in _kept(store, built["dashboard"])


def test_a_build_onto_the_dashboard_after_a_remove_lays_out(fake, world, store):
    """A Remove moves charts to the trash and off the layout; rc2 keeps a trashed chart a member of its dashboard (so a
    restore puts it back). A later build onto that dashboard still lays its charts out: the layout check does not
    expect a trashed chart the layout no longer places."""
    built = _built(fake, store, THREE_OF_POLICIES)
    charts = (built["policies_by_region"], built["policies_by_status"], built["policies_by_channel"])
    remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=charts)
    assert set(world.trashed) == set(charts) and set(charts) <= set(world.dashboards[built["dashboard"]]["members"])
    state = start_build(store, tenant=TENANT, principal=PRINCIPAL, goal="claims",
                        plan=dataclasses.replace(CLAIMS, measures_decided=True), dashboard_id=built["dashboard"])
    for _ in range(20):
        adapter = _adapter(fake)
        build = store.load_build(TENANT, state.build_id, PRINCIPAL)
        state = next_step(build, client=adapter.client, adapter=adapter, store=store, snapshot=SNAPSHOT,
                          grants=GRANTS, settings=SETTINGS)
        if state.status != "building":
            break
    assert state.status == "done", state.message
    made = {step.object_id for step in state.steps if step.kind == "chart"}
    assert _placed(world, built["dashboard"]) == made


def test_remove_deletes_made_datasets_once_unused(fake, world, store):
    """The dataset mnemiq made for the measure goes once its charts are gone."""
    built = _built(fake, store, CLAIMS)
    made = built["dataset_1"]
    remove_measure(_asking(fake, store, built["dashboard"]), "claimed",
                   chart_ids=(built["claimed_kpi"], built["claimed_by_region"]))
    assert made not in world.datasets and POLICY_DATASET in world.datasets


def test_non_editor_remove_takes_the_chart_off_and_names_it(fake, world, store):
    """A chart the person does not edit is not deleted: it is taken off the dashboard, and named with its editors."""
    built = _built(fake, store, THREE_OF_POLICIES)
    theirs = built["policies_by_channel"]
    world.charts[theirs]["editors"] = ["someone"]
    charts = (built["policies_by_region"], built["policies_by_status"], theirs)
    result = remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=charts)
    assert result.not_editor == (EditorsOf(editors=("someone",), chart_id=theirs, dataset_id=POLICY_DATASET),)
    assert theirs in world.charts and theirs not in world.trashed and theirs not in _placed(world, built["dashboard"])
    assert "someone" in result.message


def test_chart_with_a_report_is_named(fake, world, store):
    """A chart a report holds cannot be deleted: it is named and stays on the dashboard, and the measure keeps it."""
    built = _built(fake, store, THREE_OF_POLICIES)
    held = built["policies_by_status"]
    world.reported.add(held)
    charts = (built["policies_by_region"], held, built["policies_by_channel"])
    result = remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=charts)
    assert result.blocked_by_report == (held,) and held not in result.changed
    assert _placed(world, built["dashboard"]) == {held}
    assert _kept(store, built["dashboard"])["policies"].chart_ids == (held,)


def test_a_remove_sent_other_charts_than_the_measure_has_removes_nothing(fake, world, store):
    """The ids sent must be the measure's charts now: otherwise nothing is removed and the answer names the charts it
    has."""
    built = _built(fake, store, THREE_OF_POLICIES)
    with pytest.raises(ChartsChanged) as refused:
        remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=(built["policies_by_region"],))
    assert [chart.chart_id for chart in refused.value.charts] == [
        built["policies_by_region"], built["policies_by_status"], built["policies_by_channel"]]
    assert not world.trashed and "delete_chart" not in _tools(fake)


# --- save


def test_save_switches_matching_copies_and_names_the_one_changed_by_hand(fake, world, store):
    """Saved to its dataset, the measure becomes a saved metric there with its definition and format; every copy
    switches to it, and a copy changed by hand is left and named."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    by_hand = built["policies_by_status"]
    world.charts[by_hand]["params"]["metrics"][0]["sqlExpression"] = "COUNT(*)"
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    [saved] = [m for m in world.datasets[POLICY_DATASET]["metrics"] if m["metric_name"] == "policies"]
    assert saved["expression"] == "COUNT(policy_id)" and saved["verbose_name"] == "Policies"
    assert saved["d3format"] == ",d"
    assert result.changed == (built["policies_by_region"], built["policies_by_channel"])
    assert result.left_by_hand == (by_hand,) and not result.not_editor
    assert _metric(world, built["policies_by_region"]) == "policies"
    assert _metric(world, by_hand)["sqlExpression"] == "COUNT(*)"
    kept = _kept(store, built["dashboard"])["policies"]
    assert kept.saved_metric == "policies"
    assert kept.check_status[built["policies_by_region"]] is ChartStatus.CHECKED


def test_save_by_a_non_editor_of_one_chart_changes_nothing(fake, world, store):
    """Save, like Edit, changes nothing when the person does not edit every chart holding a copy, and names that
    chart's editors: the copies never split between the saved metric and the written one."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    theirs = built["policies_by_channel"]
    world.charts[theirs]["editors"] = ["someone"]
    metrics = [dict(m) for m in world.datasets[POLICY_DATASET]["metrics"]]
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert result.changed == () and result.not_editor == (EditorsOf(editors=("someone",), chart_id=theirs,
                                                                    dataset_id=POLICY_DATASET),)
    assert world.datasets[POLICY_DATASET]["metrics"] == metrics
    assert "patch_chart" not in _tools(fake) and "add_saved_metric" not in _tools(fake)
    assert _kept(store, built["dashboard"])["policies"].saved_metric is None


def test_save_retried_after_the_metric_was_saved_carries_on(fake, world, store):
    """A save whose metric Superset already holds with the measure's own definition (an earlier save whose answer
    was lost) switches the copies; one of that name with another definition is refused, and nothing changes."""
    built = _built(fake, store, THREE_OF_POLICIES)
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    world.datasets[POLICY_DATASET]["metrics"].append(
        {"metric_name": "policies", "expression": "COUNT(policy_id)", "verbose_name": "Policies", "d3format": ",d",
         "currency": None, "certified_by": None, "certification_details": None, "warning_text": None,
         "description": None})
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert set(result.changed) == {built["policies_by_region"], built["policies_by_status"],
                                   built["policies_by_channel"]}
    assert _kept(store, built["dashboard"])["policies"].saved_metric == "policies"


def test_save_onto_a_metric_of_its_name_with_another_definition_is_refused(fake, world, store):
    built = _built(fake, store, THREE_OF_POLICIES)
    world.datasets[POLICY_DATASET]["editors"].append("builder")
    world.datasets[POLICY_DATASET]["metrics"].append(
        {"metric_name": "policies", "expression": "COUNT(*)", "verbose_name": "Policies", "d3format": None,
         "currency": None, "certified_by": None, "certification_details": None, "warning_text": None,
         "description": None})
    with pytest.raises(ActionRefused, match="another definition"):
        save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert "patch_chart" not in _tools(fake)


def test_save_by_a_non_editor_changes_nothing(fake, world, store):
    """A person who does not edit the dataset is told its editors, and nothing is saved or switched."""
    built = _built(fake, store, THREE_OF_POLICIES)
    metrics = list(world.datasets[POLICY_DATASET]["metrics"])
    result = save_measure(_asking(fake, store, built["dashboard"]), "policies")
    assert result.not_editor == (EditorsOf(editors=("analyst",), dataset_id=POLICY_DATASET),)
    assert world.datasets[POLICY_DATASET]["metrics"] == metrics and result.changed == ()
    assert "patch_chart" not in _tools(fake) and "add_saved_metric" not in _tools(fake)
    assert _kept(store, built["dashboard"])["policies"].saved_metric is None


def test_the_mcp_2x_workflow_runs_this_module():
    """The actions drive `SupersetMcp` over the wire to `FakeSuperset`, so this module runs where the client meets
    mcp 2.x too: the workflow's one pytest line names it."""
    import re
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "mcp-2x.yml"
    runs = [line for line in workflow.read_text().splitlines() if re.search(r"\brun:.*\bpytest\b", line)]
    assert len(runs) == 1 and f"tests/{Path(__file__).name}" in runs[0].split()


def test_remove_leaves_a_chart_changed_by_hand_and_names_it(fake, world, store):
    """A chart whose copy someone changed by hand no longer shows the measure: Remove leaves it on the dashboard and
    names it, and deletes the others."""
    built = _built(fake, store, THREE_OF_POLICIES)
    by_hand = built["policies_by_status"]
    world.charts[by_hand]["params"]["metrics"][0]["sqlExpression"] = "COUNT(*)"
    charts = (built["policies_by_region"], by_hand, built["policies_by_channel"])
    result = remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=charts)
    assert result.left_by_hand == (by_hand,) and by_hand not in result.changed
    assert by_hand in world.charts and _placed(world, built["dashboard"]) == {by_hand}
    assert "policies" not in _kept(store, built["dashboard"])


def test_remove_counts_a_chart_already_in_the_trash_as_gone(fake, world, store):
    """A chart already moved to the trash (an earlier remove whose answer was lost, or someone in Superset) drops out
    of the list; Remove of the rest takes it off the layout too, and forgets the measure."""
    built = _built(fake, store, THREE_OF_POLICIES)
    trashed = built["policies_by_status"]
    world.trashed[trashed] = world.charts.pop(trashed)
    [shown] = list_measures(_asking(fake, store, built["dashboard"]))
    listed = tuple(chart.chart_id for chart in shown.charts)
    assert trashed not in listed
    result = remove_measure(_asking(fake, store, built["dashboard"]), "policies", chart_ids=listed)
    assert set(result.changed) == set(listed)
    assert _placed(world, built["dashboard"]) == set()
    assert "policies" not in _kept(store, built["dashboard"])


def test_an_edit_whose_second_chart_keeps_changing_puts_the_first_back(fake, world, store):
    """The copies never split: when one chart keeps changing under the edit, the charts already changed are put
    back, the dashboard keeps the old definition, and the chart is named."""
    built = _built(fake, store, THREE_OF_POLICIES)
    restless = built["policies_by_channel"]

    def hand_edit(request, _world):
        if request.get("chart_id") == restless:
            world.charts[restless]["changed_on"] = world._stamp()

    world.hooks["patch_chart"] = Hook(before=hand_edit)
    result = edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="Policies",
                          expression="COUNT(DISTINCT policy_id)", kind=MeasureKind.COUNT, currency=None,
                          description="")
    assert result.changed == () and result.could_not_read == (restless,)
    for chart_id in (built["policies_by_region"], built["policies_by_status"], restless):
        assert _metric(world, chart_id)["sqlExpression"] == "COUNT(policy_id)", chart_id
    assert _kept(store, built["dashboard"])["policies"].measure.expression == "COUNT(policy_id)"


def test_an_edit_to_a_label_another_measure_has_is_refused(fake, world, store):
    """Two measures under one label could not be told apart on a chart: the edit is refused, and nothing changes."""
    built = _built(fake, store, BuildPlan(charts=(BY_REGION, dataclasses.replace(
        BY_STATUS, measures=(WrittenRef(dataclasses.replace(POLICIES, name="others", label="Others")),))),
        measures=(POLICIES, dataclasses.replace(POLICIES, name="others", label="Others"))))
    with pytest.raises(ActionRefused, match="label"):
        edit_measure(_asking(fake, store, built["dashboard"]), "policies", label="others",
                     expression="COUNT(policy_id)", kind=MeasureKind.COUNT, currency=None, description="")
    assert "patch_chart" not in _tools(fake)


def test_a_value_that_is_not_a_finite_number_is_no_value():
    """An infinity or a NaN Superset answers is no value, said so, never a number the list answers (which JSON could
    not carry)."""
    from mnemiq.superset.measure_actions import _finite

    assert _finite("3.5") == (3.5, None)
    for value in (float("nan"), float("inf"), "-inf"):
        number, note = _finite(value)
        assert number is None and note == "its value is not a finite number"
    assert _finite("n/a")[0] is None

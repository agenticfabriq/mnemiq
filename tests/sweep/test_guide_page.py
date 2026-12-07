"""The sweep guide's page: every technique and setting the reference explains, nothing fetched over the network, the
reference's text escaped, and a planner whose configs load: Python's `config_text` with every literal the page
offers, and the page's own script, run under node where there is one, writing exactly what `config_text` writes."""

from __future__ import annotations

import copy
import html
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser

import pytest

from mnemiq.agent.modes import MODES
from mnemiq.sweep import guide
from mnemiq.sweep.config import load_config
from mnemiq.profiles import SCREEN_SUFFIX
from mnemiq.sweep.guide_page import DATASET_PLACEHOLDER, DEFAULTS, config_text, render_guide
from mnemiq.sweep.report import printed_p

from .conftest import ROLE, one_model, starter_with_evidence, tiny_files
from .test_report import sweep_with_rows
from .test_screen_evidence import evidence as screen_evidence_doc


@pytest.fixture(scope="module")
def data() -> dict:
    return guide.guide_data()


@pytest.fixture(scope="module")
def page(data) -> str:
    return render_guide(data)


def _embedded(page: str) -> dict:
    (found,) = re.findall(r'<script type="application/json" id="guide-data">(.*?)</script>', page, re.S)
    return json.loads(found)


def _all_ticks(data: dict, modes: list[str]) -> dict:
    ticks: dict[str, dict[str, list[str]]] = {}
    for s in data["settings"]:
        if s["offered"]:
            for place in (["profile"] if s["scope"] == "profile" else modes):
                ticks.setdefault(place, {})[s["name"]] = list(s["literals"])
    return ticks


def _loads(tmp_path, text_of) -> None:
    """Fills the planner's placeholders with the tiny deployment, then loads the config the way a sweep would."""
    d = tiny_files(tmp_path)
    dataset = (f"[dataset]\nquestions = {json.dumps(str(d.questions))}\nenv = {json.dumps(str(d.env))}\n"
               f"split_seed = 7\n\n[dataset.identity]\nroles = {json.dumps([ROLE])}")
    models = "[models.m]\n" + "\n".join(f"{key} = {json.dumps(value)}" for key, value in one_model(None)["m"].items())
    path = tmp_path / "sweep.toml"
    path.write_text(text_of(dataset, models))
    load_config(path)


def test_the_page_names_every_technique_and_setting(data, page):
    for name in data["techniques"]:
        assert f"<h2>{html.escape(name)}</h2>" in page
    for setting in data["settings"]:
        assert f'<h3><code>{setting["name"]}</code></h3>' in page


def test_the_page_requests_nothing_over_the_network(page):
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", page, re.I)
    assert not re.search(r"""url\(\s*["']?\s*(?:https?:)?//""", page, re.I) and "@import" not in page
    assert "<link" not in page


def test_reference_text_is_escaped(data):
    altered = copy.deepcopy(data)
    altered["techniques"] = {"Schema <form> & more": "Prose with <script>alert(1)</script> and `a<b`."}
    altered["settings"][0] = altered["settings"][0] | {"technique": "Schema <form> & more",
                                                       "what": "Reads </script><img src=x onerror=alert(1)>"}
    page = render_guide(altered)
    assert "<script>alert(1)</script>" not in page and "<img src=x" not in page
    assert "Schema &lt;form&gt; &amp; more" in page and "<code>a&lt;b</code>" in page


def test_the_embedded_data_cannot_close_its_script(data):
    altered = copy.deepcopy(data)
    altered["settings"] = [s | {"literals": ['"</script>"']} if s["offered"] else s for s in altered["settings"]]
    page = render_guide(altered)
    assert page.count("</script>") == page.count("<script") and _embedded(page)["settings"][0]["literals"] == [
        '"</script>"']


def test_the_script_carries_the_literals_python_wrote(data, page):
    shown = {s["name"]: s for s in _embedded(page)["settings"]}
    offered = {s["name"]: s for s in data["settings"] if s["offered"]}
    assert set(shown) == set(offered)
    for name, setting in offered.items():
        assert shown[name]["literals"] == setting["literals"] and shown[name]["equals_start"] == setting["equals_start"]


def test_the_planner_starts_from_nothing_ticked(page):
    assert html.escape(config_text({}, DEFAULTS, ["instant"])) in page


@pytest.mark.parametrize("start", ["defaults", "qwen2.5-coder-32b-instruct-awq"])
def test_a_config_with_every_offered_literal_loads(tmp_path, data, start):
    modes = list(MODES)
    ticks = _all_ticks(data, modes)
    _loads(tmp_path, lambda dataset, models: config_text(ticks, start, modes, dataset=dataset, models=models))


def test_each_offered_literal_alone_loads(tmp_path, data):
    for at, setting in enumerate(s for s in data["settings"] if s["offered"]):
        place = "profile" if setting["scope"] == "profile" else "instant"
        for k, literal in enumerate(setting["literals"]):
            where = tmp_path / f"{at}-{k}"
            where.mkdir()
            ticks = {place: {setting["name"]: [literal]}}
            _loads(where, lambda dataset, models, t=ticks: config_text(t, DEFAULTS, ["instant"], dataset=dataset,
                                                                       models=models))


def test_a_ticked_mode_setting_in_a_mode_not_swept_is_left_out():
    text = config_text({"thinking": {"corrector": ["false"]}}, DEFAULTS, ["instant"])
    assert "[space.thinking]" not in text and "corrector" not in text


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's script")
def test_the_pages_script_writes_what_config_text_writes(data, page):
    (script,) = re.findall(r"// configText:start\n(.*?)// configText:end", page, re.S)
    pieces = _embedded(page)["pieces"]
    cases = [({}, DEFAULTS, ["instant"]),
             (_all_ticks(data, ["instant", "deep"]), "qwen2.5-coder-32b-instruct-awq", ["instant", "deep"]),
             ({"profile": {"retrieval_k": ["16", "48"]}, "thinking": {"candidates": ["3"]}}, DEFAULTS, ["thinking"])]
    run = script + f"\nconst p = {json.dumps(pieces)};\n" + "".join(
        f"console.log(JSON.stringify(configText({json.dumps(t)}, {json.dumps(s)}, {json.dumps(m)}, p)));\n"
        for t, s, m in cases)
    said = subprocess.run(["node", "-e", run], capture_output=True, text=True, check=True).stdout.splitlines()
    assert [json.loads(line) for line in said] == [config_text(t, s, m) for t, s, m in cases]


_VOID = {"meta", "input", "br", "img", "hr", "link"}


class _Balance(HTMLParser):
    """Every element the page opens is closed, in order."""

    def __init__(self):
        super().__init__()
        self.open: list[str] = []
        self.wrong: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag not in _VOID:
            self.open.append(tag)

    def handle_endtag(self, tag):
        if not self.open or self.open[-1] != tag:
            self.wrong.append(f"</{tag}> closes {self.open[-1] if self.open else 'nothing'}")
        else:
            self.open.pop()


def _balanced(page: str) -> _Balance:
    parser = _Balance()
    parser.feed(page)
    return parser


def _node(script: str) -> list:
    said = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout.splitlines()
    return [json.loads(line) for line in said]


def _script_part(page: str, name: str) -> str:
    (found,) = re.findall(rf"// {name}:start\n(.*?)// {name}:end", page, re.S)
    return found


def test_the_page_parses_as_balanced_html(page):
    checked = _balanced(page)
    assert checked.wrong == [] and checked.open == []


def test_a_page_with_no_starters_and_no_sweep_shows_no_measured_number(tmp_path):
    empty = tmp_path / "no-starters"
    empty.mkdir()
    page = render_guide(guide.guide_data(folder=empty))
    assert "<table" not in page and "ships no starter evidence" in page and "Measured on its own" not in page
    assert _balanced(page).wrong == []


def test_a_sweeps_numbers_carry_their_conditions(tmp_path):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    data = guide.guide_data() | {"sweep": guide.sweep_results(cfg, "the tiny set")}
    page = render_guide(data)
    (row,) = re.findall(r'<tr><td>m</td><td>instant</td><td><code>"none"</code></td>.*?</tr>', page)
    cases = data["sweep"]["groups"][0]["arms"][0]["runs"][0]["cases"]
    assert f'<td class="n">{cases}</td>' in row and ">0.0625<" in row
    assert '<span class="pill pos">+4</span> <span class="pill">\u22120</span>' in row
    assert "against its start, the engine&#x27;s defaults" in page and "<th class=n>Questions</th>" in page


def test_a_run_without_a_pair_shows_no_p(tmp_path):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    sweep = guide.sweep_results(cfg, None)
    sweep["groups"][0]["arms"][0]["runs"][0]["pair"] = None
    page = render_guide(guide.guide_data() | {"sweep": sweep})
    (row,) = re.findall(r"<tr><td>m</td><td>instant</td>.*?</tr>", page)
    assert row.endswith('<td class="n">-</td><td class="n">-</td><td><span class="pill pos">kept</span></td></tr>')


def test_a_sweep_with_no_screen_says_so(tmp_path):
    cfg = sweep_with_rows(tmp_path, arms={"writer_rules=none": dict(only=4, other=0)})
    sweep = guide.sweep_results(cfg, None) | {"strategy": "check", "groups": []}
    page = render_guide(guide.guide_data() | {"sweep": sweep})
    assert "runs no screen, so no setting is measured on its own here" in page


def test_a_starter_found_by_search_is_not_called_checked(tmp_path, monkeypatch):
    folder = starter_with_evidence(tmp_path, monkeypatch, check=None, safe_by="search_from_defaults",
                                   search={"split": {"tuning": {"cases": 20, "answerable": 14},
                                                     "held_out": {"cases": 6, "answerable": 3}},
                                           "compared": {"instant": 4}, "picks": {"instant": "a"},
                                           "confirmed": None, "held_out": None})
    page = render_guide(guide.guide_data(folder=folder))
    assert "Found by a search from the engine" in page and "Checked against" not in page
    assert "holds no check results" in page


def test_the_planner_explains_its_strategy_and_check_mode(page):
    assert "screen" in page and 'strategy = &quot;check&quot;' in page


def test_the_dataset_placeholder_names_a_json_list():
    assert 'questions = "questions.json"' in DATASET_PLACEHOLDER   # one JSON list, as the sweep reads it


def test_a_config_with_no_mode_is_refused():
    with pytest.raises(ValueError, match="at least one mode"):
        config_text({}, DEFAULTS, [])


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's script")
def test_the_pages_script_refuses_no_mode_too(page):
    script = _script_part(page, "configText") + (
        "try { configText({}, 'defaults', [], {}); console.log(JSON.stringify('written')); }"
        " catch (e) { console.log(JSON.stringify(String(e.message))); }")
    (said,) = _node(script)
    assert "at least one mode" in said


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's script")
def test_a_typed_number_is_written_only_as_the_engine_reads_it(tmp_path, page):
    cases = [("retrieval_k", "48", "48"), ("retrieval_k", "0", None), ("retrieval_k", "1.5", None),
             ("retrieval_k", "1000000000000000000000", None), ("llm_seed", "9007199254740993", None),
             ("llm_seed", "-3", "-3"), ("verify_threshold", "1", "1.0"), ("verify_threshold", "0.25", "0.25"),
             ("verify_threshold", "1.5", None), ("budget_s", "0", None), ("budget_s", "1e3", "1000.0")]
    settings = {s["name"]: s for s in guide.guide_data()["settings"]}
    script = _script_part(page, "literalOf") + "".join(
        f"console.log(JSON.stringify(literalOf({json.dumps(settings[name])}, {json.dumps(text)})));\n"
        for name, text, _ in cases)
    assert _node(script) == [want for _, _, want in cases]
    for at, (name, _, literal) in enumerate(c for c in cases if c[2] is not None):
        where = tmp_path / str(at)
        where.mkdir()
        place = "profile" if settings[name]["scope"] == "profile" else "instant"
        ticks = {place: {name: [literal]}}
        _loads(where, lambda dataset, models, t=ticks: config_text(t, DEFAULTS, ["instant"], dataset=dataset,
                                                                   models=models))


def test_the_page_has_a_light_and_a_dark_theme_and_prints_light(page):
    assert 'data-theme-pick="light"' in page and 'data-theme-pick="dark"' in page
    assert ':root[data-theme="dark"]' in page and "@media (prefers-color-scheme: dark)" in page
    (printed,) = re.findall(r"@media print \{ html:root[^{]*\{ ([^}]*) \}", page)
    assert "--ground: #F4F5F7;" in printed   # paper is always the light theme
    # a theme picked earlier is applied before the page draws, from the head
    assert page.index("mnemiq-guide-theme") < page.index("<body>")


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the page's script")
@pytest.mark.parametrize("start, modes, ticks", [
    (DEFAULTS, ["instant", "thinking"], {"profile": {"retrieval_k": ["16", "36"]},
                                         "thinking": {"corrector": ["true", "false"]}}),
    ("qwen2.5-coder-32b-instruct-awq", ["instant", "thinking"],
     {"profile": {"writer_temperature": ["0.0"], "retrieval_k": ["36"]}, "instant": {"corrector": ["true"]},
      "thinking": {"corrector": ["true"]}}),
    (DEFAULTS, ["instant", "thinking", "deep"], {"profile": {"card_style": ['"ddl"']}, "deep": {"candidates": ["3"]}}),
])
def test_the_planners_arm_count_is_the_engines(tmp_path, data, page, start, modes, ticks):
    from mnemiq.sweep.arms import screen_arms

    settings = {s["name"]: s for s in data["settings"]}
    script = _script_part(page, "armsOf") + (
        f"console.log(JSON.stringify(armsOf({json.dumps(ticks)}, {json.dumps(start)}, {json.dumps(modes)}, "
        f"{json.dumps(settings)})));")
    (counted,) = _node(script)
    _loads(tmp_path, lambda dataset, models: config_text(ticks, start, modes, dataset=dataset, models=models))
    engine = sum(1 for arm in screen_arms(load_config(tmp_path / "sweep.toml")) if arm.changes)
    assert counted == engine


# --- screen evidence on the page ----------------------------------------------------------------------------------


def _screen_page(tmp_path, monkeypatch, doc: dict, sweep: dict | None = None) -> str:
    from tests.starter_fixtures import starter_folder

    folder = starter_folder(tmp_path, monkeypatch, {})
    (folder / f"{doc['build']}{SCREEN_SUFFIX}").write_text(json.dumps(doc, indent=2))
    data = guide.guide_data(folder=folder)
    return render_guide(data | ({"sweep": sweep} if sweep is not None else {}))


def _block(page: str, setting: str) -> str:
    start = page.index(f'id="s-{setting}"')
    return page[start:page.index('<div class="setting"', start + 1) if '<div class="setting"' in page[start + 1:]
                else len(page)]


def test_a_screen_files_rows_show_under_their_own_line(tmp_path, monkeypatch):
    page = _screen_page(tmp_path, monkeypatch, screen_evidence_doc())
    block = _block(page, "retrieval_k")
    assert "Measured on its own by the screen evidence for <code>fixture-2.5-build</code>" in block
    assert "fixture-questions" in block and "20 questions to tune on" in block and "2 runs per arm" in block
    assert "an earlier engine" in block and "against the engine's defaults" in block
    assert f">{printed_p({'only': 4, 'other': 1}, one_sided=True)}<" in block
    assert '<span class="tag alone">measured on its own</span>' in block
    assert ("engine 0.1.0.dev0 (an earlier engine) refuses <code>true</code> in instant"
            in _block(page, "judge"))
    assert "<li>screen fixture-2.5-build</li>" in page


def test_a_changed_default_is_said(tmp_path, monkeypatch):
    doc = screen_evidence_doc()
    doc["measured"]["instant"]["start_values"]["retrieval_k"] = "16"
    block = _block(_screen_page(tmp_path, monkeypatch, doc), "retrieval_k")
    assert "measured against <code>16</code>; the default is now <code>24</code>" in block


def test_a_setting_the_engine_lost_is_counted_on_the_page(tmp_path, monkeypatch):
    doc = screen_evidence_doc()
    doc["measured"]["instant"]["arms"][0]["change"] = "retired_setting"
    page = _screen_page(tmp_path, monkeypatch, doc)
    assert "1 arm for a setting this engine no longer has" in page and "retired_setting" not in page


def test_a_sweep_and_a_screen_file_show_side_by_side(tmp_path, monkeypatch):
    (tmp_path / "sweep").mkdir()
    cfg = sweep_with_rows(tmp_path / "sweep", arms={"retrieval_k=36": dict(only=4, other=0)})
    page = _screen_page(tmp_path, monkeypatch, screen_evidence_doc(), sweep=guide.sweep_results(cfg, "the tiny set"))
    block = _block(page, "retrieval_k")
    assert "Measured on its own in the sweep <code>tiny</code>" in block
    assert "Measured on its own by the screen evidence for <code>fixture-2.5-build</code>" in block
    assert block.count("<table>") == 2


def test_with_no_screen_file_the_page_is_as_before(tmp_path, monkeypatch):
    # A starters folder of the test's own with no screen file in it: the shipped one now holds a screen.
    from tests.starter_fixtures import starter_folder

    folder = starter_folder(tmp_path, monkeypatch, {})
    page = render_guide(guide.guide_data(folder=folder))
    assert "by the screen evidence for" not in page and "<li>screen " not in page


def test_the_shipped_screen_evidence_reaches_the_page(page):
    assert "by the screen evidence for <code>qwen2.5-coder-32b-instruct-awq</code>" in page



def test_made_up_answers_not_measured_drop_their_column(tmp_path, monkeypatch):
    doc = screen_evidence_doc()
    doc["made_up_measured"] = False
    block = _block(_screen_page(tmp_path, monkeypatch, doc), "retrieval_k")
    assert "<th class=n>Made up</th>" not in block and "Made-up answers were not measured" in block
    (tmp_path / "again").mkdir()
    measured = _block(_screen_page(tmp_path / "again", monkeypatch, screen_evidence_doc()), "retrieval_k")
    assert "<th class=n>Made up</th>" in measured


def test_both_scopes_of_a_setting_are_told_apart(tmp_path, monkeypatch):
    doc = screen_evidence_doc()
    instant = doc["measured"]["instant"]
    arm = instant["arms"][0]
    instant["arms"] = [arm | {"change": "card_style", "value": '"ddl"'},
                       arm | {"change": "instant.card_style", "value": '"bare"'}]
    instant["start_values"] = {"card_style": '"cards"', "instant.card_style": "unset", "instant.judge": "false"}
    block = _block(_screen_page(tmp_path, monkeypatch, doc), "card_style")
    assert "the default is now" not in block   # each change against its own start value
    assert block.count("<td><code>&quot;ddl&quot;</code></td>") + block.count('<td><code>"ddl"</code></td>') == 2
    assert "instant&#x27;s own" in block or "instant's own" in block

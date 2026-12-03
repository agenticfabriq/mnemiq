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

import pytest

from mnemiq.agent.modes import MODES
from mnemiq.sweep import guide
from mnemiq.sweep.config import load_config
from mnemiq.sweep.guide_page import DEFAULTS, config_text, render_guide

from .conftest import ROLE, one_model, tiny_files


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
    assert page.count("</script>") == 2 and _embedded(page)["settings"][0]["literals"] == ['"</script>"']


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

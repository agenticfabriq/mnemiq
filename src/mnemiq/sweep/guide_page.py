"""The sweep guide as one self-contained HTML page: the settings by technique, what was measured, and a planner.

The page makes no network request (inline style and script, system fonts) so it opens from a file and can be sent as
an attachment. It shows only what `guide_data` read. Its planner writes a sweep config from TOML literals Python wrote
(the settings reference's values worth trying); the one text its script writes itself is a number a reader types,
after checking it against the limits the engine declares. `config_text` is the planner's assembly in Python, which the
script mirrors line for line, so the tests can load what the page would write.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence

from mnemiq.agent.modes import MODES
from mnemiq.settings_reference import NO_TECHNIQUE

DEFAULTS = "defaults"

# The planner's fixed parts. The page writes [dataset] and [models] as placeholders for the reader to fill in.
HEADER = ("# A sweep written by the mnemiq sweep guide. Fill in [dataset] and [models], then run\n"
          "#   mnemiq sweep plan --config sweep.toml\n"
          "# which prices the sweep and lists any arm the engine refuses before anything runs.")
SWEEP_BLOCK = '[sweep]\nname = "first-sweep"\nout = "sweeps/first-sweep"'
DATASET_PLACEHOLDER = ("[dataset]\n"
                       'questions = "questions.json"    # your questions, one JSON list, each with its gold SQL\n'
                       'env = ".env"                    # the env file of the deployment to sweep\n'
                       "split_seed = 7\n\n"
                       "[dataset.identity]\n"
                       'roles = ["analyst"]             # the roles the sweep asks as')
MODELS_PLACEHOLDER = ("[models.m]\n"
                      'llm_model = "your-model-id"\n'
                      'llm_base_url = "http://localhost:8000/v1"\n'
                      'api_key_env = "MODEL_API_KEY"   # the name of the variable that holds the key, never the key')
STRATEGY_NOTE = ("It uses the default strategy: a screen tries each ticked value alone against the start, then a grid "
                 "combines the values the screen kept. To compare one profile with the engine's defaults instead, with "
                 'no search, start from it and set strategy = "check" under [search].')
REFUSED_NOTE = ("Some values are refused in some modes or from some starts. mnemiq sweep plan lists those arms and "
                "skips them before anything runs.")
NOT_ON_ITS_OWN = "Not yet measured on its own in the evidence this page read."


def config_text(ticks: Mapping[str, Mapping[str, Sequence[str]]], start: str, modes: Sequence[str], *,
                dataset: str | None = None, models: str | None = None) -> str:
    """The sweep config the planner writes: `ticks` maps `profile` and each mode to each setting's ticked literals.
    `dataset` and `models` replace the placeholders (the tests fill them; the page never does). A sweep runs at least
    one mode, so a config with none is refused rather than written."""
    if not modes:
        raise ValueError("a sweep runs at least one mode: pick one")
    parts = [HEADER, "modes = [" + ", ".join(json.dumps(mode) for mode in modes) + "]", SWEEP_BLOCK,
             dataset or DATASET_PLACEHOLDER, models or MODELS_PLACEHOLDER]
    if start != DEFAULTS:
        parts.append("[start]\nstarter = " + json.dumps(start))
    for place, header in [("profile", "[space]"), *((mode, f"[space.{mode}]") for mode in MODES if mode in modes)]:
        chosen = {name: values for name, values in ticks.get(place, {}).items() if values}
        if chosen:
            parts.append(header + "\n" + "\n".join(f"{name} = [{', '.join(chosen[name])}]" for name in sorted(chosen)))
    return "\n\n".join(parts) + "\n"


_SCRIPT = r"""
const data = JSON.parse(document.getElementById('guide-data').textContent);
// configText:start
function configText(ticks, start, modes, p) {
  if (!modes.length) throw new Error('a sweep runs at least one mode: pick one');
  const parts = [p.header, 'modes = [' + modes.map(m => JSON.stringify(m)).join(', ') + ']', p.sweep, p.dataset, p.models];
  if (start !== 'defaults') parts.push('[start]\nstarter = ' + JSON.stringify(start));
  const places = [['profile', '[space]']].concat(p.modes.filter(m => modes.includes(m)).map(m => [m, '[space.' + m + ']']));
  for (const [place, header] of places) {
    const chosen = ticks[place] || {};
    const names = Object.keys(chosen).filter(n => chosen[n].length).sort();
    if (names.length) parts.push(header + '\n' + names.map(n => n + ' = [' + chosen[n].join(', ') + ']').join('\n'));
  }
  return parts.join('\n\n') + '\n';
}
// configText:end
const settings = Object.fromEntries(data.settings.map(s => [s.name, s]));
const startPick = document.getElementById('start');
const modePicks = Array.from(document.querySelectorAll('input[name="mode"]'));
const out = document.getElementById('config'), count = document.getElementById('count');
function chosenModes() { return modePicks.filter(b => b.checked).map(b => b.value); }
function boxes() { return Array.from(document.querySelectorAll('input[data-literal]')); }
function update() {
  const start = startPick.value, modes = chosenModes(), ticks = {};
  let ticked = 0, arms = 0;
  document.querySelectorAll('.row[data-place]').forEach(row => {
    const place = row.dataset.place;
    row.hidden = place !== 'profile' && !modes.includes(place);
  });
  for (const box of boxes()) {
    const s = settings[box.dataset.name], place = box.dataset.place, same = (s.equals_start[start] || {})[place] || [];
    const chip = box.closest('.chip');
    chip.classList.toggle('same', same.includes(box.dataset.literal));
    if (!box.checked || (place !== 'profile' && !modes.includes(place))) continue;
    ((ticks[place] = ticks[place] || {})[box.dataset.name] = ticks[place][box.dataset.name] || []).push(box.dataset.literal);
    ticked += 1; if (!same.includes(box.dataset.literal)) arms += 1;
  }
  const exportable = modes.length > 0;
  document.getElementById('copy').disabled = !exportable; document.getElementById('download').disabled = !exportable;
  if (!exportable) { out.textContent = ''; count.textContent = 'Pick at least one mode to sweep: a sweep runs one or more.'; return; }
  out.textContent = configText(ticks, start, modes, data.pieces);
  count.textContent = ticked === 0 ? 'Nothing ticked yet.' :
    `${ticked} value${ticked === 1 ? '' : 's'} ticked, ${arms} of them ${arms === 1 ? 'an arm' : 'arms'} the screen will try.`;
}
// literalOf:start
function literalOf(s, text) {
  const t = text.trim();
  if (s.kind === 'int' ? !/^-?\d+$/.test(t) : !/^-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(t)) return null;
  const v = Number(t), b = s.bounds;
  // a whole number past 2^53 would be written rounded, or as a float the engine refuses
  if (!Number.isFinite(v) || (s.kind === 'int' && !Number.isSafeInteger(v))) return null;
  if (('ge' in b && v < b.ge) || ('gt' in b && v <= b.gt) || ('le' in b && v > b.le) || ('lt' in b && v >= b.lt)) return null;
  if (s.kind === 'int') return String(v);
  const f = String(v);
  return /[.eE]/.test(f) ? f : f + '.0';
}
// literalOf:end
document.querySelectorAll('form.add').forEach(form => form.addEventListener('submit', e => {
  e.preventDefault();
  const s = settings[form.dataset.name], input = form.querySelector('input'), why = form.querySelector('.why');
  const literal = literalOf(s, input.value);
  if (literal === null) { why.textContent = form.dataset.takes; return; }
  why.textContent = '';
  const row = form.closest('.row'), place = row.dataset.place;
  let box = boxes().find(b => b.dataset.name === s.name && b.dataset.place === place && b.dataset.literal === literal);
  if (!box) {
    const chip = document.createElement('label'); chip.className = 'chip';
    box = document.createElement('input'); box.type = 'checkbox';
    Object.assign(box.dataset, {name: s.name, place: place, literal: literal});
    const code = document.createElement('code'); code.textContent = literal;
    const same = document.createElement('span'); same.className = 'no-arm'; same.textContent = 'same as the start: no arm';
    chip.append(box, code, same); form.before(chip); box.addEventListener('change', update);
  }
  box.checked = true; input.value = ''; update();
}));
boxes().forEach(b => b.addEventListener('change', update));
startPick.addEventListener('change', update); modePicks.forEach(b => b.addEventListener('change', update));
document.getElementById('copy').addEventListener('click', () => navigator.clipboard && navigator.clipboard.writeText(out.textContent));
document.getElementById('download').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out.textContent], {type: 'application/toml'}));
  a.download = 'sweep.toml'; a.click(); URL.revokeObjectURL(a.href);
});
update();
"""

_STYLE = """
:root { --paper: #fbfcfc; --ink: #18212b; --muted: #59636e; --rule: #d8dde2; --accent: #23479a;
  --wash: #e9eef8; --kept: #276c45; --sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --serif: Charter, "Bitstream Charter", "Iowan Old Style", Georgia, serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 16px/1.5 var(--sans); }
.page { display: grid; grid-template-columns: minmax(0, 46rem) minmax(20rem, 26rem); gap: 3rem; max-width: 78rem;
  margin: 0 auto; padding: 2.5rem 1.5rem 4rem; }
header.top { grid-column: 1 / -1; max-width: 46rem; }
h1 { font: 600 2.4rem/1.1 var(--serif); margin: 0 0 .6rem; letter-spacing: -.01em; }
h2 { font: 600 1.55rem/1.2 var(--serif); margin: 3rem 0 .75rem; }
h3 { font: 600 1.05rem/1.3 var(--sans); margin: 0; }
.lead { font: 1.15rem/1.55 var(--serif); margin: 0 0 1rem; max-width: 40rem; }
.read { color: var(--muted); font-size: .92rem; margin: 0; }
.prose { font: 1.02rem/1.65 var(--serif); max-width: 42rem; }
.prose p { margin: 0 0 .8rem; }
code { font: .88em var(--mono); background: #eef1f4; padding: .05em .3em; border-radius: 3px; }
section.technique { border-top: 2px solid var(--ink); margin-top: 3rem; }
section.technique > h2 { margin-top: .6rem; }
.setting { padding: 1.1rem 0 1.2rem; border-bottom: 1px solid var(--rule); }
.setting h3 code { font-size: 1rem; background: none; padding: 0; }
.what { margin: .3rem 0 .6rem; max-width: 42rem; }
dl.facts { display: grid; grid-template-columns: max-content 1fr; gap: .2rem 1rem; margin: 0 0 .6rem; font-size: .92rem; }
dl.facts dt { color: var(--muted); }
dl.facts dd { margin: 0; }
.try { margin: .4rem 0; font-size: .92rem; }
.try .lab { color: var(--muted); margin-right: .4rem; }
.row { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; margin: .25rem 0; }
.row .place { min-width: 4.5rem; color: var(--muted); }
.chip { display: inline-flex; align-items: center; gap: .35rem; border: 1px solid var(--rule); border-radius: 999px;
  padding: .1rem .6rem .1rem .45rem; background: #fff; cursor: pointer; }
.chip:has(input:checked) { border-color: var(--accent); background: var(--wash); }
.chip .no-arm { display: none; color: var(--muted); font-size: .82rem; }
.chip.same .no-arm { display: inline; }
.chip code { background: none; padding: 0; }
form.add { display: inline-flex; gap: .3rem; align-items: center; }
form.add input { width: 6rem; font: inherit; padding: .1rem .4rem; border: 1px solid var(--rule); border-radius: 4px; }
form.add button, .planner button { font: inherit; border: 1px solid var(--accent); color: var(--accent); background: #fff;
  border-radius: 4px; padding: .1rem .6rem; cursor: pointer; }
form.add .why { color: #9a2b23; font-size: .85rem; }
.measured { margin: .5rem 0 0; color: var(--muted); font-size: .92rem; }
.measured.has { color: var(--ink); overflow-x: auto; }
table { border-collapse: collapse; font-size: .9rem; margin: .4rem 0 .8rem; }
th, td { text-align: left; padding: .25rem .7rem .25rem 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { font-weight: 600; }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
.kept { color: var(--kept); font-weight: 600; }
.starter, .sweep { border-left: 3px solid var(--rule); padding-left: 1rem; margin: 1rem 0 1.5rem; }
.caveat { color: var(--muted); font-size: .9rem; }
.planner { position: sticky; top: 1rem; align-self: start; max-height: calc(100vh - 2rem); overflow: auto;
  background: #fff; border: 1px solid var(--rule); border-top: 4px solid var(--accent); padding: 1rem 1.1rem; }
.planner h2 { margin: 0 0 .4rem; font-size: 1.3rem; }
.planner p { font-size: .9rem; margin: .4rem 0; }
.planner label, .planner fieldset { font-size: .92rem; }
.planner fieldset { border: 0; padding: 0; margin: .5rem 0; }
.planner pre { font: .8rem/1.45 var(--mono); background: #f3f5f7; padding: .7rem; overflow: auto; white-space: pre-wrap;
  overflow-wrap: anywhere;
  border-radius: 4px; max-height: 50vh; }
.planner .note { color: var(--muted); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 960px) { .page { grid-template-columns: minmax(0, 1fr); } .planner { position: static; max-height: none; } }
@media print { .planner, .try, form.add { display: none !important; } .page { display: block; } body { background: #fff; } }
"""


def _e(text: object) -> str:
    return html.escape(str(text), quote=True)


def _inline(text: str) -> str:
    """The reference's inline markdown, escaped first: code, bold, and a link's text (its target is another doc)."""
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return re.sub(r"\[([^\]]+)\]\([^)\s]*\)", r"\1", out)


def _prose(text: str) -> str:
    blocks = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        if lines and all(line.lstrip().startswith(("- ", "* ")) for line in lines):
            blocks.append("<ul>" + "".join(f"<li>{_inline(line.lstrip()[2:])}</li>" for line in lines) + "</ul>")
        elif block.strip():
            blocks.append(f"<p>{_inline(' '.join(line.strip() for line in lines))}</p>")
    return "\n".join(blocks)


def _takes(setting: Mapping) -> str:
    kind, bounds = setting["kind"], setting["bounds"]
    if kind == "bool":
        return "true or false"
    if kind == "choice":
        return "one of " + ", ".join(f'"{choice}"' for choice in setting["choices"])
    if kind in ("int", "float"):
        noun = "a whole number" if kind == "int" else "a number"
        if "ge" in bounds and "le" in bounds:
            return f"{noun} from {bounds['ge']:g} to {bounds['le']:g}"
        words = {"ge": "of at least", "gt": "above", "le": "of at most", "lt": "below"}
        limits = [f"{words[key]} {bounds[key]:g}" for key in ("ge", "gt", "le", "lt") if key in bounds]
        return noun + (" " + " and ".join(limits) if limits else "")
    return "text"


def _id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _counts_cells(counts: Mapping, made_up: bool) -> str:
    cells = [counts["right"], counts["wrong"], counts["declined"]] + ([counts["made_up"]] if made_up else [])
    return "".join(f'<td class="n">{_e(cell)}</td>' for cell in cells)


def _measured(setting: Mapping, data: Mapping) -> str:
    rows = []
    sweep = data.get("sweep")
    for group in (sweep or {}).get("groups", []):
        start_runs = {run["run"]: run for run in (group["start"] or {}).get("runs", [])}
        for arm in group["arms"]:
            if arm["setting"] != setting["name"]:
                continue
            for run in arm["runs"]:
                start, pair = start_runs.get(run["run"]), run["pair"]
                rows.append(
                    f"<tr><td>{_e(group['model'])}</td><td>{_e(group['mode'])}</td><td>{_inline(arm['shown'])}"
                    f"</td><td class=\"n\">{_e(run['run'])}</td><td class=\"n\">{_e(run['cases'])}</td>"
                    f"{_counts_cells(run, True)}<td class=\"n\">{_e(start['right']) if start else '-'}</td>"
                    f"<td class=\"n\">{_e(f'{pair['only']}/{pair['other']}') if pair else '-'}</td>"
                    f"<td class=\"n\">{_e(pair['p']) if pair else '-'}</td>"
                    f"<td>{'<span class=kept>kept</span>' if arm['kept'] else 'dropped'}</td></tr>")
    notes = []
    for starter in data["starters"]:
        for place, changed in starter["changes"].items():
            if setting["name"] in changed:
                where = "" if place == "profile" else f" in {place}"
                notes.append(f"The starter <code>{_e(starter['name'])}</code> sets it to "
                             f"{_inline(changed[setting['name']])}{_e(where)}, measured only together with its other "
                             f'settings (<a href="#starters">the starters</a>).')
    if not rows:
        return f'<p class="measured">{_e(NOT_ON_ITS_OWN)}{" " + " ".join(notes) if notes else ""}</p>'
    head = ("<tr><th>Model</th><th>Mode</th><th>Value</th><th class=n>Run</th><th class=n>Questions</th>"
            "<th class=n>Right</th><th class=n>Wrong</th><th class=n>Declined</th><th class=n>Made up</th>"
            "<th class=n>Start right</th><th class=n>Only/other</th><th class=n>p (one-sided)</th><th>Screen</th></tr>")
    starts = "; ".join(f"{_e(model)} against its start, {_e(start)}" for model, start in sweep["starts"].items())
    return (f'<div class="measured has"><p>Measured on its own in the sweep <code>{_e(sweep["name"])}</code>'
            f'{"" if sweep["dataset"] is None else " on " + _e(sweep["dataset"])}: {starts}. Only/other counts the '
            "questions this value got right where the start did not, and the reverse.</p>"
            f"<table>{head}{''.join(rows)}</table>{''.join(f'<p>{note}</p>' for note in notes)}</div>")


def _tries(setting: Mapping, modes: Sequence[str]) -> str:
    if not setting["offered"]:
        return ""
    places = ["profile"] if setting["scope"] == "profile" else list(modes)
    takes = f"{setting['name']} takes {_takes(setting)}."
    rows = []
    for place in places:
        chips = "".join(
            f'<label class="chip"><input type="checkbox" data-name="{_e(setting["name"])}" data-place="{_e(place)}" '
            f'data-literal="{_e(literal)}"><code>{_e(literal)}</code>'
            f'<span class="no-arm">same as the start: no arm</span></label>' for literal in setting["literals"])
        add = ""
        if setting["kind"] in ("int", "float"):
            add = (f'<form class="add" data-name="{_e(setting["name"])}" data-takes="{_e(takes)}">'
                   f'<input aria-label="Another value of {_e(setting["name"])}" inputmode="decimal">'
                   f'<button type="submit">Add</button><span class="why" role="status"></span></form>')
        label = "" if place == "profile" else f'<span class="place">{_e(place)}</span>'
        rows.append(f'<div class="row" data-place="{_e(place)}">{label}{chips}{add}</div>')
    return ('<div class="try"><span class="lab">Worth trying (guidance, not a measurement):</span>'
            + "".join(rows) + "</div>")


def _setting(setting: Mapping, data: Mapping) -> str:
    defaults = setting["defaults"]
    if list(defaults) == ["profile"]:
        default = f"<dt>Default</dt><dd>{_inline(defaults['profile'])}</dd>"
    else:
        default = "".join(f"<dt>{_e('Profile' if place == 'profile' else place.capitalize())}</dt><dd>{_inline(value)}"
                          "</dd>" for place, value in defaults.items())
    return (f'<div class="setting" id="s-{_e(setting["name"])}"><h3><code>{_e(setting["name"])}</code></h3>'
            f'<p class="what">{_inline(setting["what"])}</p>'
            f'<dl class="facts">{default}<dt>Takes</dt><dd>{_e(_takes(setting))}</dd></dl>'
            f"{_tries(setting, data['modes'])}{_measured(setting, data)}</div>")


def _starters(data: Mapping) -> str:
    if not data["starters"]:
        return ('<section id="starters"><h2>Starters</h2><p class="caveat">This engine ships no starter evidence, so '
                "this page holds no measured result of one.</p></section>")
    parts = ['<section id="starters"><h2>Starters</h2><p class="prose">A starter is a profile the engine ships for '
             "one model build, with the evidence it was made from. Where its evidence holds check results, they are its "
             "settings together against the engine's defaults, not any one setting's effect.</p>"]
    for starter in data["starters"]:
        build, dataset, rule = starter["model_build"], starter["dataset"], starter["rule"]
        changes = "; ".join(
            ("" if place == "profile" else f"in {place}: ")
            + ", ".join(f"<code>{_e(name)}</code> {_inline(value)}" for name, value in changed.items())
            for place, changed in starter["changes"].items() if changed) or "nothing"
        made_up = starter["made_up_measured"]
        parts.append(
            f'<div class="starter"><h3><code>{_e(starter["name"])}</code></h3><dl class="facts">'
            f"<dt>Model</dt><dd>{_e(build['model'])}, {_e(build['quantization'])}, served by {_e(build['server'])} "
            f"{_e(build['server_version'])} on {_e(build['gpu'])}</dd>"
            f"<dt>Questions</dt><dd>{_e(dataset['name'])}"
            f"{'' if str(dataset['questions']) in dataset['name'] else f', {dataset['questions']} questions'}</dd>"
            + (f"<dt>Checked</dt><dd>Checked against the engine's defaults, {_e(rule['repeats'])} runs"
               if starter["safe_by"] == "check" else
               "<dt>Found</dt><dd>Found by a search from the engine's defaults, confirmed on held-out questions")
            + f", published {_e(starter['published'])}</dd><dt>Changes</dt><dd>{changes}</dd>"
            + (f"<dt>Left unset</dt><dd>{', '.join(f'<code>{_e(n)}</code>' for n in starter['held_unset'])}</dd>"
               if starter["held_unset"] else "") + "</dl>")
        if starter["check"] is None:
            parts.append('<p class="caveat">Its evidence holds no check results: no number is shown for it.</p>')
        for mode, runs in (starter["check"] or {}).items():
            width = 4 if made_up else 3
            counted = ("<th class=n>Right</th><th class=n>Wrong</th><th class=n>Declined</th>"
                       + ("<th class=n>Made up</th>" if made_up else ""))
            head = (f"<tr><th></th><th colspan={width}>The starter</th><th colspan={width}>The engine's defaults</th>"
                    f"<th></th></tr><tr><th>Run</th>{counted}{counted}<th class=n>Questions</th></tr>")
            body = "".join(f"<tr><td>{_e(run['run'])}</td>{_counts_cells(run['start'], made_up)}"
                           f"{_counts_cells(run['defaults'], made_up)}<td class=n>{_e(run['start']['cases'])}</td></tr>"
                           for run in runs)
            parts.append(f"<p>In {_e(mode)}, the starter against the engine's defaults:</p><table>{head}{body}</table>")
        if not made_up:
            parts.append('<p class="caveat">Made-up answers were not measured: every question in this set has an '
                         "answer, so none could be made up.</p>")
        for mode, names in starter["unmeasured_modes"].items():
            parts.append(f'<p class="caveat">Not measured in {_e(mode)}, where its profile-wide '
                         f"{', '.join(f'<code>{_e(n)}</code>' for n in names)} also applies.</p>")
        parts.append("</div>")
    return "".join(parts) + "</section>"


def _sweep(data: Mapping) -> str:
    sweep = data.get("sweep")
    if sweep is None:
        return ""
    models = ", ".join(f"<code>{_e(name)}</code> ({_e(model)})" for name, model in sweep["models"].items())
    state = "partial: the sweep has not finished its rounds" if sweep["partial"] else "finished"
    note = f'<p class="caveat">{_e(sweep["note"])}</p>' if sweep["note"] else ""
    starts = ", ".join(f"<code>{_e(name)}</code> from {_e(start)}" for name, start in sweep["starts"].items())
    if sweep["strategy"] == "screen-then-grid":
        how = ("<p>Each setting below shows the screen's arms that changed it alone, each run with the questions it "
               "was graded on. The p is the one-sided p the screen keeps an arm by, as <code>mnemiq sweep report</code>"
               " prints it.</p>")
    else:
        how = (f"<p>This sweep's strategy, {_e(sweep['strategy'])}, runs no screen, so no setting is measured on its "
               "own here; <code>mnemiq sweep report</code> shows what it measured.</p>")
    return (f'<section id="sweep"><h2>The sweep <code>{_e(sweep["name"])}</code></h2><div class="sweep">'
            f'<dl class="facts"><dt>Questions</dt><dd>{_e(sweep["dataset"] or "not named")}</dd>'
            f"<dt>Models</dt><dd>{models}</dd><dt>Starts</dt><dd>{starts}</dd>"
            f"<dt>Runs</dt><dd>{_e(sweep['repeats'])} per arm</dd>"
            f"<dt>State</dt><dd>{_e(state)}</dd></dl>{note}{how}</div></section>")


def _planner(data: Mapping) -> str:
    starts = "".join(f'<option value="{_e(s)}">{_e("the engine’s defaults" if s == DEFAULTS else s)}</option>'
                     for s in data["starts"])
    modes = "".join(f'<label><input type="checkbox" name="mode" value="{_e(m)}"{" checked" if m == "instant" else ""}>'
                    f" {_e(m)}</label> " for m in data["modes"])
    return (f'<aside class="planner" aria-label="Your sweep"><h2>Your sweep</h2><p>Tick the values worth trying '
            "beside each setting, and this writes the sweep config that measures them on your own questions.</p>"
            f'<label>Start from <select id="start">{starts}</select></label><fieldset><legend>Modes to sweep'
            f'</legend>{modes}</fieldset><p id="count">Nothing ticked yet.</p><p class="note">{_e(STRATEGY_NOTE)}</p>'
            f'<p class="note">{_e(REFUSED_NOTE)}</p>'
            f'<pre id="config">{_e(config_text({}, DEFAULTS, ["instant"]))}</pre>'
            '<p><button id="copy" type="button">Copy</button> <button id="download" type="button">Download sweep.toml'
            "</button></p><p>Then fill in <code>[dataset]</code> and <code>[models]</code> and run "
            "<code>mnemiq sweep plan --config sweep.toml</code> for its hours and cost, <code>mnemiq sweep run</code>, "
            "<code>mnemiq sweep report</code> and <code>mnemiq sweep propose</code>.</p></aside>")


def _embedded(data: Mapping) -> str:
    keep = ("name", "scope", "kind", "bounds", "literals", "equals_start")
    payload = {"settings": [{key: s[key] for key in keep} for s in data["settings"] if s["offered"]],
               "pieces": {"header": HEADER, "sweep": SWEEP_BLOCK, "dataset": DATASET_PLACEHOLDER,
                          "models": MODELS_PLACEHOLDER, "modes": list(MODES)}}
    text = json.dumps(payload, ensure_ascii=True)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_guide(data: Mapping) -> str:
    """The whole page, from `guide_data`'s dict."""
    by_technique: dict[str, list[Mapping]] = {}
    for setting in data["settings"]:
        by_technique.setdefault(setting["technique"], []).append(setting)
    sections = []
    for name, prose in data["techniques"].items():
        sections.append(f'<section class="technique" id="t-{_id(name)}"><h2>{_e(name)}</h2>'
                        f'<div class="prose">{_prose(prose)}</div>'
                        + "".join(_setting(s, data) for s in by_technique.get(name, [])) + "</section>")
    plain = by_technique.get(NO_TECHNIQUE, [])
    if plain:
        sections.append('<section class="technique" id="t-plain"><h2>Plain parameters</h2><div class="prose"><p>'
                        "Settings no technique describes: where the model is served, its window, and the engine's "
                        "own checks on it. Explained here, not offered to sweep.</p></div>"
                        + "".join(_setting(s, data) for s in plain) + "</section>")
    read = ["the settings reference"]
    read += [f"starter evidence for <code>{_e(s['name'])}</code>" for s in data["starters"]] or ["no starter evidence"]
    if data.get("sweep"):
        read.append(f"the sweep <code>{_e(data['sweep']['name'])}</code>")
    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>mnemiq settings guide</title><style>{_STYLE}</style></head><body><div class=\"page\">"
        '<header class="top"><h1>mnemiq settings guide</h1><p class="lead">What each setting does, what has been '
        "measured and under which conditions, and a sweep that measures the rest on your own questions.</p>"
        f'<p class="read">Engine {_e(data["engine"])}, generated {_e(data["generated"])}. Read: {", ".join(read)}.'
        "</p></header><main>" + _sweep(data) + "".join(sections) + _starters(data) + "</main>" + _planner(data)
        + f'</div><script type="application/json" id="guide-data">{_embedded(data)}</script>'
        f"<script>{_SCRIPT}</script></body></html>\n")

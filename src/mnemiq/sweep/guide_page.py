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
HEADER = ("# Written by the mnemiq sweep guide.\n"
          "# Fill in [dataset] and [models], then run\n"
          "#   mnemiq sweep plan --config sweep.toml\n"
          "# which prices the sweep and lists any arm\n"
          "# the engine refuses before anything runs.")
SWEEP_BLOCK = '[sweep]\nname = "first-sweep"\nout = "sweeps/first-sweep"'
DATASET_PLACEHOLDER = ("[dataset]\n"
                       "# Questions with gold SQL, one JSON list.\n"
                       'questions = "questions.json"\n'
                       "# The env file of the deployment to sweep.\n"
                       'env = ".env"\n'
                       "split_seed = 7\n\n"
                       "[dataset.identity]\n"
                       "# The roles the sweep asks as.\n"
                       'roles = ["analyst"]')
MODELS_PLACEHOLDER = ("[models.m]\n"
                      'llm_model = "your-model-id"\n'
                      'llm_base_url = "http://localhost:8000/v1"\n'
                      "# The name of the variable holding the key,\n"
                      "# never the key itself.\n"
                      'api_key_env = "MODEL_API_KEY"')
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
  let ticked = 0;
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
    ticked += 1;
  }
  document.getElementById('ticked').textContent = ticked;
  document.getElementById('arms').textContent = modes.length ? armsOf(ticks, start, modes, settings) : 0;
  const exportable = modes.length > 0;
  document.getElementById('copy').disabled = !exportable; document.getElementById('download').disabled = !exportable;
  if (!exportable) { out.textContent = ''; count.textContent = 'Pick at least one mode to sweep: a sweep runs one or more.'; return; }
  out.textContent = configText(ticks, start, modes, data.pieces);
  count.textContent = ticked === 0 ? 'Nothing ticked yet.' :
    'A whole-profile value is an arm in each mode swept; a value equal to the start\u2019s adds none.';
}
// armsOf:start
function armsOf(ticks, start, modes, settings) {
  // one arm per mode for a whole-profile value, one for a mode's own value, none for a value equal to the start's
  let arms = 0;
  for (const [place, chosen] of Object.entries(ticks)) {
    for (const [name, literals] of Object.entries(chosen)) {
      const same = (settings[name].equals_start[start] || {})[place] || [];
      const fresh = literals.filter(l => !same.includes(l)).length;
      arms += place === 'profile' ? fresh * modes.length : (modes.includes(place) ? fresh : 0);
    }
  }
  return arms;
}
// armsOf:end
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
document.getElementById('copy').addEventListener('click', e => {
  const button = e.currentTarget;
  if (!navigator.clipboard) return;
  navigator.clipboard.writeText(out.textContent).then(() => {
    button.textContent = 'Copied'; setTimeout(() => { button.textContent = 'Copy'; }, 1500);
  }, () => {});
});
document.getElementById('download').addEventListener('click', () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out.textContent], {type: 'application/toml'}));
  a.download = 'sweep.toml'; a.click(); URL.revokeObjectURL(a.href);
});
const themeButtons = Array.from(document.querySelectorAll('[data-theme-pick]'));
function shownTheme() {
  return document.documentElement.dataset.theme
    || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
}
function markTheme() { themeButtons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.themePick === shownTheme()))); }
themeButtons.forEach(b => b.addEventListener('click', () => {
  document.documentElement.dataset.theme = b.dataset.themePick;
  try { localStorage.setItem('mnemiq-guide-theme', b.dataset.themePick); } catch (e) {}
  markTheme();
}));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', markTheme);
markTheme();
update();
"""
# Before the page draws: a theme the reader picked earlier, so a dark reader never sees a light flash.
_EARLY = ("try{var t=localStorage.getItem('mnemiq-guide-theme');"
          "if(t==='light'||t==='dark')document.documentElement.dataset.theme=t}catch(e){}")

# The page's two themes (the sweep planner mockup's palette): light by default, dark when the system asks for it or the
# reader picks it with the toggle, and always light on paper.
_LIGHT = {"ground": "#F4F5F7", "surface": "#FFFFFF", "raised": "#FAFBFC", "ink": "#16181D", "prose": "#2A2F38",
          "muted": "#5C6270", "faint": "#858B98", "line": "#DFE2E8", "line-soft": "#ECEEF2", "accent": "#2F4B99",
          "accent-w": "#E8ECF8", "on-accent": "#FFFFFF", "pos": "#1F7A4D", "pos-w": "#E3F2EA", "neg": "#A8382F",
          "neg-w": "#FAE9E7", "code": "#EEF0F4", "night": "#152230", "night-ink": "#DBE4EE", "tray": "#F7F9FC",
          "tray-line": "#C9D3E0", "shadow": "0 1px 2px rgba(22,24,29,.06), 0 6px 18px rgba(22,24,29,.05)"}
_DARK = {"ground": "#101216", "surface": "#181B21", "raised": "#1E222A", "ink": "#E8EAEE", "prose": "#C9CED6",
         "muted": "#9AA1AE", "faint": "#757D8B", "line": "#2A2F39", "line-soft": "#232830", "accent": "#8FA6E8",
         "accent-w": "#1E2740", "on-accent": "#101216", "pos": "#5FCB92", "pos-w": "#14281E", "neg": "#E8827A",
         "neg-w": "#2E1A18", "code": "#232830", "night": "#0C0E12", "night-ink": "#D5DCE6", "tray": "#1B1F26",
         "tray-line": "#343B47", "shadow": "0 1px 2px rgba(0,0,0,.4), 0 6px 18px rgba(0,0,0,.3)"}


def _tokens(theme: Mapping[str, str]) -> str:
    return " ".join(f"--{name}: {value};" for name, value in theme.items())


_STYLE = f"""
:root {{ {_tokens(_LIGHT)} color-scheme: light; }}
:root[data-theme="dark"] {{ {_tokens(_DARK)} color-scheme: dark; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ {_tokens(_DARK)} color-scheme: dark; }} }}
@media print {{ html:root:not([data-print]), html:root[data-theme] {{ {_tokens(_LIGHT)} color-scheme: light; }} }}
""" + """
:root { --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 1rem; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
body { margin: 0; background: var(--ground); color: var(--ink); font: 15px/1.55 var(--sans); }
a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 2px; }
code { font: .87em var(--mono); background: var(--code); padding: .06em .3em; border-radius: 3px; }

.masthead { background: var(--surface); border-bottom: 1px solid var(--line); }
.masthead .inner { max-width: 80rem; margin: 0 auto; padding: 1.6rem 1.5rem 1.4rem; display: flex; gap: 2rem;
  justify-content: space-between; align-items: flex-start; flex-wrap: wrap; }
.masthead h1 { font: 600 1.55rem/1.2 var(--sans); margin: 0 0 .35rem; letter-spacing: -.01em; }
.masthead .lead { margin: 0; color: var(--muted); max-width: 44rem; }
.masthead .side { flex: none; }
.pills { list-style: none; margin: .8rem 0 0; padding: 0; display: flex; gap: .35rem; flex-wrap: wrap; }
.pills li { font: .76rem var(--mono); color: var(--muted); border: 1px solid var(--line); border-radius: 4px;
  padding: .12rem .45rem; background: var(--raised); }
.theme { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.theme button { border: 0; border-radius: 0; background: var(--surface); color: var(--muted); font-size: .8rem;
  padding: .2rem .7rem; }
.theme button + button { border-left: 1px solid var(--line); }
.theme button[aria-pressed="true"] { background: var(--accent-w); color: var(--accent); font-weight: 600; }

.page { display: grid; grid-template-columns: minmax(0, 1fr) 24rem; gap: 2rem; max-width: 80rem; margin: 0 auto;
  padding: 1.6rem 1.5rem 5rem; align-items: start; }
main { min-width: 0; }

.toc { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .8rem 1.1rem .9rem; }
.toc p { margin: 0 0 .4rem; font-weight: 600; font-size: .88rem; }
.toc ul { list-style: none; margin: 0; padding: 0; columns: 3 12rem; column-gap: 1.5rem; font-size: .88rem; }
.toc li { break-inside: avoid; padding: .08rem 0; }
.toc a { color: var(--ink); text-decoration: none; }
.toc a:hover { color: var(--accent); text-decoration: underline; }
.toc .count { color: var(--faint); font-variant-numeric: tabular-nums; margin-left: .3rem; }

section.technique, #starters, #sweep { margin-top: 2.4rem; }
.section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem;
  border-bottom: 1px solid var(--line); padding-bottom: .35rem; margin-bottom: .75rem; }
h2 { font: 600 1.2rem/1.3 var(--sans); margin: 0; }
.section-head .count { color: var(--faint); font-size: .8rem; white-space: nowrap; }
.prose { line-height: 1.65; max-width: 46rem; color: var(--prose); }
.prose p { margin: 0 0 .7rem; }

.setting { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .85rem 1.1rem .9rem;
  margin: .65rem 0; }
.setting:target { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-w); }
.setting-head { display: flex; align-items: center; gap: .5rem; flex-wrap: wrap; }
h3 { margin: 0; font-size: 1rem; }
h3 code { background: none; padding: 0; font-size: .98rem; font-weight: 600; color: var(--ink); }
.tag { font-size: .72rem; color: var(--muted); border: 1px solid var(--line); border-radius: 3px; padding: .02rem .4rem;
  white-space: nowrap; background: var(--raised); }
.tag.alone { color: var(--pos); border-color: transparent; background: var(--pos-w); font-weight: 600; }
.what { margin: .25rem 0 .6rem; max-width: 46rem; }
.modes { display: flex; flex-wrap: wrap; margin: 0 0 .45rem; border: 1px solid var(--line); border-radius: 6px;
  width: fit-content; max-width: 100%; overflow: hidden; background: var(--raised); }
.modes .cell { padding: .28rem .75rem .32rem; border-right: 1px solid var(--line); min-width: 6rem; }
.modes .cell:last-child { border-right: 0; }
.modes .label { display: block; font-size: .7rem; color: var(--faint); }
.modes .value { font-size: .88rem; }
.modes .value code { background: none; padding: 0; }
.takes { margin: 0; font-size: .85rem; color: var(--muted); }
.takes strong { color: var(--ink); font-weight: 500; }

.try { margin: .7rem 0 0; padding: .55rem .75rem .6rem; background: var(--tray); border: 1px dashed var(--tray-line);
  border-radius: 6px; font-size: .88rem; }
.try .lab { display: block; color: var(--muted); font-size: .8rem; margin-bottom: .3rem; }
.row { display: flex; flex-wrap: wrap; align-items: center; gap: .35rem; margin: .25rem 0; }
.row .place { min-width: 4.4rem; color: var(--muted); font-size: .82rem; }
.chip { display: inline-flex; align-items: center; gap: .35rem; border: 1px solid var(--line); border-radius: 4px;
  padding: .1rem .55rem .1rem .4rem; background: var(--surface); cursor: pointer; font-size: .82rem;
  transition: background .12s, border-color .12s; }
.chip:hover { border-color: var(--accent); }
.chip input { accent-color: var(--accent); margin: 0; }
.chip code { background: none; padding: 0; }
.chip:has(input:checked) { border-color: var(--accent); background: var(--accent-w); color: var(--accent); font-weight: 500; }
.chip .no-arm { display: none; color: var(--muted); font-size: .74rem; font-weight: 400; }
.chip.same { border-style: dashed; }
.chip.same .no-arm { display: inline; }
form.add { display: inline-flex; gap: .3rem; align-items: center; margin-left: .2rem; }
form.add input { width: 6rem; font: inherit; font-size: .84rem; padding: .12rem .45rem; border: 1px solid var(--line);
  border-radius: 4px; background: var(--surface); color: var(--ink); }
form.add .why { color: var(--neg); font-size: .8rem; }
button { font: inherit; font-size: .85rem; border-radius: 5px; padding: .22rem .75rem; cursor: pointer;
  border: 1px solid var(--accent); color: var(--accent); background: var(--surface); }
button:hover { background: var(--accent-w); }
button.primary { background: var(--accent); color: var(--on-accent); font-weight: 600; }
button.primary:hover { filter: brightness(1.08); background: var(--accent); }
button:disabled { opacity: .45; cursor: not-allowed; }

.measured { margin: .7rem 0 0; color: var(--muted); font-size: .85rem; padding-left: .65rem; border-left: 3px solid var(--line); }
.measured.has { color: var(--ink); border-left-color: var(--pos); overflow-x: auto; }
.measured p { margin: 0 0 .35rem; }
.measured td:first-child { white-space: nowrap; }
table { border-collapse: collapse; font-size: .84rem; margin: .35rem 0 .55rem; }
th, td { text-align: left; padding: .26rem .7rem .26rem 0; border-bottom: 1px solid var(--line-soft); vertical-align: bottom; }
th { font-weight: 600; color: var(--muted); font-size: .76rem; border-bottom-color: var(--line); }
th[colspan] { color: var(--ink); border-bottom: 2px solid var(--accent); }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
.pill { display: inline-block; font: 600 .78rem var(--mono); padding: .02rem .4rem; border-radius: 3px; background: var(--raised);
  color: var(--muted); font-variant-numeric: tabular-nums; }
.pill.pos { background: var(--pos-w); color: var(--pos); }
.pill.neg { background: var(--neg-w); color: var(--neg); }

.starter, .sweep { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: .9rem 1.1rem;
  margin: .65rem 0; overflow-x: auto; }
dl.facts { display: grid; grid-template-columns: max-content 1fr; gap: .2rem 1.1rem; margin: .5rem 0 .7rem; font-size: .88rem; }
dl.facts dt { color: var(--muted); }
dl.facts dd { margin: 0; }
.caveat { color: var(--muted); font-size: .84rem; }

.planner { position: sticky; top: 1rem; max-height: calc(100vh - 2rem); overflow: auto; background: var(--surface);
  border: 1px solid var(--line); border-radius: 8px; box-shadow: var(--shadow); padding: 1rem 1.1rem 1.1rem; }
.planner h2 { font-size: 1.1rem; }
.planner .intro { font-size: .85rem; color: var(--muted); margin: .25rem 0 .8rem; }
.planner .field { display: block; font-size: .8rem; color: var(--muted); margin: .6rem 0 .25rem; }
.planner select { font: inherit; font-size: .88rem; width: 100%; padding: .3rem .45rem; border: 1px solid var(--line);
  border-radius: 5px; background: var(--surface); color: var(--ink); }
.planner fieldset { border: 0; padding: 0; margin: 0; }
.planner legend { font-size: .8rem; color: var(--muted); padding: 0; margin: .7rem 0 .3rem; }
.planner .modes-pick { display: flex; gap: .35rem; flex-wrap: wrap; }
.stats { display: grid; grid-template-columns: 1fr 1fr; gap: .1rem 1rem; margin: .9rem 0 .2rem; padding: .7rem .1rem 0;
  border-top: 1px solid var(--line); }
.stats .label { font-size: .8rem; color: var(--muted); }
.stats .big { font: 600 1.5rem/1.2 var(--mono); font-variant-numeric: tabular-nums; }
#count { margin: .2rem 0 .6rem; font-size: .8rem; color: var(--muted); }
.planner pre { font: .74rem/1.5 var(--mono); background: var(--night); color: var(--night-ink); padding: .75rem .85rem;
  border-radius: 6px; border: 1px solid var(--line); overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere;
  max-height: 44vh; margin: 0; }
.planner .actions { display: flex; gap: .5rem; margin: .65rem 0 .2rem; }
.planner .actions .primary { flex: 1; }
.planner .next { font-size: .8rem; color: var(--muted); }
.planner .notes { font-size: .78rem; color: var(--muted); border-top: 1px solid var(--line); margin-top: .8rem; padding-top: .2rem; }
.planner .notes p { margin: .45rem 0; }

:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 1040px) { .page { grid-template-columns: minmax(0, 1fr); } .planner { position: static; max-height: none; } }
@media print { .planner, .toc, .try, form.add, .theme { display: none !important; } .page { display: block; }
  .setting, .starter, .sweep { break-inside: avoid; box-shadow: none; } }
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


def _settings_count(settings: Sequence) -> str:
    return f"{len(settings)} setting{'' if len(settings) == 1 else 's'}"


def _id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _pair_pills(pair: Mapping) -> str:
    """The pair as the report counts it: right only with this value (+), right only with the start (-)."""
    only, other = pair["only"], pair["other"]
    return (f'<span class="pill{" pos" if only else ""}">+{_e(only)}</span> '
            f'<span class="pill{" neg" if other else ""}">\u2212{_e(other)}</span>')


def _counts_cells(counts: Mapping, made_up: bool) -> str:
    cells = [counts["right"], counts["wrong"], counts["declined"]] + ([counts["made_up"]] if made_up else [])
    return "".join(f'<td class="n">{_e(cell)}</td>' for cell in cells)


def _rows(setting: Mapping, groups: Sequence[Mapping], *, made_up: bool = True) -> list[str]:
    """Each run of each arm in `groups` that changed `setting` alone, as a row of the measured table: a made-up count
    only where made-up answers could be measured, and a mode's own change of a profile setting said to be the mode's."""
    rows = []
    for group in groups:
        start_runs = {run["run"]: run for run in (group["start"] or {}).get("runs", [])}
        for arm in group["arms"]:
            if arm["setting"] != setting["name"]:
                continue
            for run in arm["runs"]:
                start, pair = start_runs.get(run["run"]), run["pair"]
                own = ("." in arm.get("change", "") and setting["scope"] == "profile")
                value = _inline(arm["shown"]) + (f" ({_e(group['mode'])}'s own)" if own else "")
                rows.append(
                    f"<tr><td>{_e(group['model'])}</td><td>{_e(group['mode'])}</td><td>{value}"
                    f"</td><td class=\"n\">{_e(run['run'])}</td><td class=\"n\">{_e(run['cases'])}</td>"
                    f"{_counts_cells(run, made_up)}<td class=\"n\">{_e(start['right']) if start else '-'}</td>"
                    f"<td class=\"n\">{_pair_pills(pair) if pair else '-'}</td>"
                    f"<td class=\"n\">{_e(pair['p']) if pair else '-'}</td>"
                    f"<td>{'<span class=\"pill pos\">kept</span>' if arm['kept'] else '<span class=pill>dropped</span>'}"
                    "</td></tr>")
    return rows


def _head(made_up: bool = True) -> str:
    return ("<tr><th>Model</th><th>Mode</th><th>Value</th><th class=n>Run</th><th class=n>Questions</th>"
            "<th class=n>Right</th><th class=n>Wrong</th><th class=n>Declined</th>"
            + ("<th class=n>Made up</th>" if made_up else "")
            + "<th class=n>Start right</th><th class=n>Only/other</th><th class=n>p (one-sided)</th><th>Screen</th></tr>")


_HEAD = _head()
_NO_MADE_UP = "Made-up answers were not measured: every question it tuned on has an answer, so none could be made up."
_ONLY_OTHER = "Only/other counts the questions this value got right where the start did not, and the reverse."


def _today(setting: Mapping, place: str) -> str | None:
    """The setting's default in `place` today, as the reference writes it, less its backticks."""
    cell = setting["defaults"].get(place) or setting["defaults"].get("profile")
    return None if cell is None else cell.strip("`")


def _place(change: str) -> str:
    """Where a change sets its setting: a mode's own (`instant.corrector`), or the profile's."""
    return change.partition(".")[0] if "." in change else "profile"


def _screen_notes(setting: Mapping, screen: Mapping) -> list[str]:
    """What a published screen says of `setting` beside its rows: a default that has changed since a change was measured
    against it, each change against its own place's default, and the values the screen's engine refused."""
    notes, said = [], set()
    c = screen["conditions"]
    engine = f"engine {_e(c['engine'])} ({'this engine' if c['same_engine'] else 'an earlier engine'})"
    for group in screen["groups"]:
        for arm in group["arms"]:
            if arm["setting"] != setting["name"] or (group["mode"], arm["change"]) in said:
                continue
            said.add((group["mode"], arm["change"]))
            now = _today(setting, _place(arm["change"]))
            if arm["then"] is not None and now is not None and arm["then"] != now:
                notes.append(f"In {_e(group['mode'])}, <code>{_e(arm['change'])}</code> was measured against "
                             f"<code>{_e(arm['then'])}</code>; the default is now <code>{_e(now)}</code>.")
        notes += [f"For {_e(screen['build'])}, {engine} refuses <code>{_e(refused['value'])}</code> in "
                  f"{_e(group['mode'])}." for refused in group["refused"] if refused["setting"] == setting["name"]]
    return notes


def _measured(setting: Mapping, data: Mapping) -> str:
    blocks = []
    sweep = data.get("sweep")
    if sweep and (rows := _rows(setting, sweep.get("groups", []))):
        starts = "; ".join(f"{_e(model)} against its start, {_e(start)}" for model, start in sweep["starts"].items())
        blocks.append(f'<p>Measured on its own in the sweep <code>{_e(sweep["name"])}</code>'
                      f'{"" if sweep["dataset"] is None else " on " + _e(sweep["dataset"])}: {starts}. {_ONLY_OTHER}'
                      f"</p><table>{_HEAD}{''.join(rows)}</table>")
    for screen in data.get("screens") or []:
        c = screen["conditions"]
        made_up = c.get("made_up_measured", True)
        rows, said = _rows(setting, screen["groups"], made_up=made_up), _screen_notes(setting, screen)
        if rows:
            engine = "this engine" if c["same_engine"] else "an earlier engine"
            blocks.append(f'<p>Measured on its own by the screen evidence for <code>{_e(screen["build"])}</code>, on '
                          f'{_e(c["dataset"])}, {_e(c["tuning"])} questions to tune on, {_e(c["repeats"])} runs per '
                          f"arm, engine {_e(c['engine'])} ({engine}), against the engine's defaults. {_ONLY_OTHER}</p>"
                          f"<table>{_head(made_up)}{''.join(rows)}</table>"
                          + ("" if made_up else f'<p class="caveat">{_e(_NO_MADE_UP)}</p>'))
        blocks += [f"<p>{note}</p>" for note in said]
    notes = []
    for starter in data["starters"]:
        for place, changed in starter["changes"].items():
            if setting["name"] in changed:
                where = "" if place == "profile" else f" in {place}"
                notes.append(f"The starter <code>{_e(starter['name'])}</code> sets it to "
                             f"{_inline(changed[setting['name']])}{_e(where)}, measured only together with its other "
                             f'settings (<a href="#starters">the starters</a>).')
    starter_notes = "".join(f"<p>{note}</p>" for note in notes)
    if not any("<table>" in block for block in blocks):
        return (f'<div class="measured"><p>{_e(NOT_ON_ITS_OWN)}</p>{"".join(blocks)}{starter_notes}</div>')
    return f'<div class="measured has">{"".join(blocks)}{starter_notes}</div>'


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


def _groups(data: Mapping) -> list[Mapping]:
    """Every screen group the page shows: the given sweep's, then each published screen's."""
    return [*(data.get("sweep") or {}).get("groups", []),
            *(group for screen in data.get("screens") or [] for group in screen["groups"])]


def _measured_alone(setting: Mapping, data: Mapping) -> bool:
    return any(arm["setting"] == setting["name"] for group in _groups(data) for arm in group["arms"])


def _setting(setting: Mapping, data: Mapping) -> str:
    defaults = setting["defaults"]
    cells = "".join(
        f'<div class="cell"><span class="label">'
        f'{_e("Default" if list(defaults) == ["profile"] else "Profile" if place == "profile" else place.capitalize())}'
        f'</span><span class="value">{_inline(value)}</span></div>' for place, value in defaults.items())
    tags = [f'<span class="tag">{"per mode" if setting["scope"] == "mode" else "whole profile"}</span>']
    if setting["technique"] == NO_TECHNIQUE:
        tags = ['<span class="tag">not swept</span>']
    if _measured_alone(setting, data):
        tags.append('<span class="tag alone">measured on its own</span>')
    return (f'<div class="setting" id="s-{_e(setting["name"])}"><div class="setting-head">'
            f'<h3><code>{_e(setting["name"])}</code></h3>{"".join(tags)}</div>'
            f'<p class="what">{_inline(setting["what"])}</p>'
            f'<div class="modes">{cells}</div><p class="takes">Takes <strong>{_e(_takes(setting))}</strong></p>'
            f"{_tries(setting, data['modes'])}{_measured(setting, data)}</div>")


def _starters(data: Mapping) -> str:
    if not data["starters"]:
        return ('<section id="starters"><div class="section-head"><h2>Starters</h2></div><p class="caveat">This '
                "engine ships no starter evidence, so this page holds no measured result of one.</p></section>")
    parts = ['<section id="starters"><div class="section-head"><h2>Starters</h2></div><p class="prose">A starter is a profile the engine ships for '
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


def _screens(data: Mapping) -> str:
    """Each published screen's conditions, the modes it did not measure, and the arms it holds for settings this
    engine no longer has, which no setting shows."""
    screens = data.get("screens") or []
    if not screens:
        return ""
    parts = ['<section id="screens"><div class="section-head"><h2>Screen evidence</h2></div><p class="prose">A '
             "published screen tried each value alone against the engine's defaults, on one model build. Each "
             "setting above shows what it measured.</p>"]
    for screen in screens:
        c = screen["conditions"]
        parts.append(f'<div class="sweep"><h3><code>{_e(screen["build"])}</code></h3><dl class="facts">'
                     f"<dt>Model</dt><dd>{_e(c['model'])}</dd><dt>Questions</dt><dd>{_e(c['dataset'])}, "
                     f"{_e(c['tuning'])} to tune on</dd><dt>Runs</dt><dd>{_e(c['repeats'])} per arm</dd>"
                     f"<dt>Engine</dt><dd>{_e(c['engine'])} "
                     f"({'this engine' if c['same_engine'] else 'an earlier engine'})</dd>"
                     f"<dt>Published</dt><dd>{_e(c['published'])}</dd></dl>")
        for mode, why in screen["unmeasured"].items():
            reason = "the search ran out of room" if why == "no_room" else "the engine refused its start"
            parts.append(f'<p class="caveat">Not measured in {_e(mode)}: {reason}.</p>')
        if screen["lost"]:
            parts.append(f'<p class="caveat">{_e(screen["lost"])} arm{"" if screen["lost"] == 1 else "s"} for a '
                         "setting this engine no longer has, not shown.</p>")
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
    return (f'<section id="sweep"><div class="section-head"><h2>The sweep <code>{_e(sweep["name"])}</code></h2></div>'
            '<div class="sweep">'
            f'<dl class="facts"><dt>Questions</dt><dd>{_e(sweep["dataset"] or "not named")}</dd>'
            f"<dt>Models</dt><dd>{models}</dd><dt>Starts</dt><dd>{starts}</dd>"
            f"<dt>Runs</dt><dd>{_e(sweep['repeats'])} per arm</dd>"
            f"<dt>State</dt><dd>{_e(state)}</dd></dl>{note}{how}</div></section>")


def _planner(data: Mapping) -> str:
    starts = "".join(f'<option value="{_e(s)}">{_e("the engine’s defaults" if s == DEFAULTS else s)}</option>'
                     for s in data["starts"])
    modes = "".join(f'<label class="chip"><input type="checkbox" name="mode" value="{_e(m)}"'
                    f'{" checked" if m == "instant" else ""}><span>{_e(m)}</span></label>' for m in data["modes"])
    return (f'<aside class="planner" aria-label="Your sweep"><h2>Your sweep</h2><p class="intro">Tick the values '
            "worth trying beside each setting, and this writes the sweep config that measures them on your own "
            'questions.</p><label class="field" for="start">Start from</label><select id="start">'
            f'{starts}</select><fieldset><legend>Modes to sweep</legend><div class="modes-pick">{modes}</div></fieldset>'
            '<div class="stats"><span class="label">Values ticked</span><span class="label">Arms the screen will '
            'try</span><span class="big" id="ticked">0</span><span class="big" id="arms">0</span></div>'
            f'<p id="count">Nothing ticked yet.</p><pre id="config">{_e(config_text({}, DEFAULTS, ["instant"]))}</pre>'
            '<div class="actions"><button id="download" class="primary" type="button">Download sweep.toml</button>'
            '<button id="copy" type="button">Copy</button></div><p class="next">Then fill in <code>[dataset]</code> and '
            "<code>[models]</code> and run <code>mnemiq sweep plan --config sweep.toml</code> for its hours and cost, "
            "then <code>mnemiq sweep run</code>, <code>report</code> and <code>propose</code>.</p>"
            f'<div class="notes"><p>{_e(STRATEGY_NOTE)}</p><p>{_e(REFUSED_NOTE)}</p></div></aside>')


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
        found = by_technique.get(name, [])
        sections.append(f'<section class="technique" id="t-{_id(name)}"><div class="section-head"><h2>{_e(name)}</h2>'
                        f'<span class="count">{_settings_count(found)}</span></div>'
                        f'<div class="prose">{_prose(prose)}</div>'
                        + "".join(_setting(s, data) for s in found) + "</section>")
    plain = by_technique.get(NO_TECHNIQUE, [])
    if plain:
        sections.append('<section class="technique" id="t-plain"><div class="section-head"><h2>Plain parameters</h2>'
                        f'<span class="count">{_settings_count(plain)}</span></div><div class="prose"><p>'
                        "Settings no technique describes: where the model is served, its window, and the engine's "
                        "own checks on it. Explained here, not offered to sweep.</p></div>"
                        + "".join(_setting(s, data) for s in plain) + "</section>")
    index = [(f"t-{_id(name)}", name, len(by_technique.get(name, []))) for name in data["techniques"]]
    index += [("t-plain", "Plain parameters", len(plain))] if plain else []
    index += [("starters", "Starters", None)] + ([("sweep", "The sweep", None)] if data.get("sweep") else [])
    toc = ('<nav class="toc" aria-label="On this page"><p>On this page</p><ul>' + "".join(
        f'<li><a href="#{_e(anchor)}">{_e(title)}</a>'
        + (f'<span class="count">{count}</span>' if count else "") + "</li>" for anchor, title, count in index)
        + "</ul></nav>")
    read = [f"engine {data['engine']}", f"generated {data['generated']}"]
    read += [f"starter {s['name']}" for s in data["starters"]] or ["no starter evidence"]
    read += [f"screen {s['build']}" for s in data.get("screens") or []]
    if data.get("sweep"):
        read.append(f"sweep {data['sweep']['name']}")
    pills = "".join(f"<li>{_e(item)}</li>" for item in read)
    return (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>mnemiq settings guide</title><script>{_EARLY}</script><style>{_STYLE}</style></head><body>"
        '<header class="masthead"><div class="inner"><div><h1>mnemiq settings guide</h1><p class="lead">What each '
        "setting does, what has been measured and under which conditions, and a sweep that measures the rest on your "
        f'own questions.</p><ul class="pills" aria-label="What this page read">{pills}</ul></div><div class="side">'
        '<div class="theme" role="group" aria-label="Theme"><button type="button" data-theme-pick="light" '
        'aria-pressed="false">Light</button><button type="button" data-theme-pick="dark" aria-pressed="false">Dark'
        '</button></div></div></div></header><div class="page"><main>' + toc + _sweep(data) + "".join(sections)
        + _starters(data) + _screens(data) + "</main>" + _planner(data)
        + f'</div><script type="application/json" id="guide-data">{_embedded(data)}</script>'
        f"<script>{_SCRIPT}</script></body></html>\n")

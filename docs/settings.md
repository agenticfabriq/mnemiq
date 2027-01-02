# Settings

mnemiq is one engine with many ways to run it. This page explains every setting it has, in four words:

- **Technique:** an idea about how to answer a question well, such as letting the SQL writer reason before it writes,
  or showing it the bare schema instead of described tables. Many come from published NL2SQL work and from other
  systems. mnemiq builds each one in its own code.
- **Setting:** one named value. A setting either turns a technique on or tunes it, or is a plain parameter with no
  technique behind it, such as the model's address or how long an answer may take.
- **Profile:** a named set of setting values for one deployment, usually one model on one kind of data. It lists only
  what differs from the deployment's own settings, and only settings a profile may change. See
  [profiles.md](profiles.md).
- **Mode:** `instant`, `thinking` or `deep`. Each mode has its own values for a few settings, and a profile can change
  them mode by mode.

Which techniques help depends on the model and the data, so the way to choose is to measure: run each candidate
profile as one arm of an experiment, beside the others, over questions with known answers.
[Finding the right settings](profiles.md#finding-the-right-settings) says how, and `mnemiq sweep` runs such an
experiment for you: see [sweeps.md](sweeps.md).

## Where a setting is set

- **The deployment** sets a setting in the environment as `MNEMIQ_` and its name in capitals: `retrieval_k` is
  `MNEMIQ_RETRIEVAL_K`. Two names differ: `default_mode` is `MNEMIQ_MODE`, and `verify_override` is `MNEMIQ_VERIFY`.
  A true or false setting takes `1` or `0`.
- **A profile** sets any of the [profile settings](#profile-settings) by name in the profiles file, and the
  [per-mode settings](#per-mode-settings) in a section named for the mode.
- **Without a profiles file,** the per-mode settings go in `MNEMIQ_MODE_SETTINGS` as JSON, for example
  `{"instant": {"card_style": "bare"}}`.

A value set for a mode wins over that mode's own value, a value a profile sets wins over the deployment's, and
anything left unset keeps the default in the tables below.

```toml
[profiles.qwen32b-bare-t0]
roles = ["analyst"]
llm_base_url = "http://127.0.0.1:8000/v1"
llm_model = "qwen2.5-coder-32b"
api_key_env = "LOCAL_LLM_KEY"
writer_temperature = 0.0          # Repeatable sampling

[profiles.qwen32b-bare-t0.instant]
card_style = "bare"               # Schema form, in instant mode only
```

**A setting that can hold a credential never prints.** Each key, token, password and secret, each DSN, and each setting
ending in `_url` is left out when the settings are printed (their `repr` and `str`), and when anything holding them is:
a URL can carry a user and password, or a key in its query or fragment. Where mnemiq's own words name one of these URLs,
in a refusal, a warning, a log line or a record, they name it without its user, password or any query or fragment
parameter named like a credential, and as `(unreadable url)` where a raw `?` or `#` in its password leaves no way to
tell where the password ends; the log lines httpx, httpcore and openai write for the model clients are read by their
shape: each URL in them named the same way, a header's value withheld unless the header is one of the diagnostic ones
mnemiq lists by its exact name and the value is in that header's own form (a rate limit a count or a duration), an
exception by its type and status, with no traceback (their DEBUG lines no longer carry one), and a line of theirs mnemiq
does not know replaced by a fixed one; and a failed Verity call is logged by its kind, its status, its endpoint and, for
a refusal whose body carries one, Verity's refusal code (`invalid_page_limit`), never by the error's own text or the
body's words, a refused redirect by its destination. One of these URLs is named whole: `oidc_end_session_url`, the
identity provider's public sign-out page, which the browser is given (by `/v1/whoami`, and in the answer to a request
the API refuses) so that Sign out can end there; one carrying a user name or password, or a query parameter named like a
credential, is refused at startup. A Verity endpoint (`verity_records_url`, `verity_token_url`, `verity_traces_url`)
that is not an http or https URL, holds a user or password, or holds whitespace or a control character in what urllib
sends, a character outside ASCII there (a host goes in its `xn--` form) or a port that is not a number is refused at
startup as well (read as urllib reads it: whitespace at the ends stripped, the fragment, from the last `#`, never sent,
and the port read percent-decoded, as urllib decodes it, so `:8%30` is port 80), since no request to it could be sent as
written: mnemiq calls Verity through urllib, which sends no user or password, and the service client's id and secret are
settings of their own. The code that connects reads each value as it is set.

## Techniques

Each technique below names the settings that choose it. The tables after this section give every setting's default.

### Schema form

What the SQL writer is shown about each table, set by `card_style`. `cards`, the default, shows each table's columns,
types and keys with the descriptions and code meanings enrichment found. `ddl` shows `CREATE TABLE` statements, for a
model trained on them. `bare` shows `CREATE TABLE` with names, types and keys alone. Retrieval always searches the
cards, whichever form the writer is shown. A frontier model makes use of the descriptions; a smaller model can do
better with less text in front of it. It can be set per mode.

### Schema retrieval

How many schema cards go into the writer's prompt, picked by how close they are to the question: `retrieval_k`. More
raises the chance that the right table is in front of the writer and makes the prompt longer, so a model with a small
context window may need fewer. The default of 24 was measured on the Spider 2.0-lite benchmark.

### Approved corrections

`corrections_min_similarity`. People can keep the right SQL for a question mnemiq got wrong, and approve it
([corrections.md](corrections.md)). Unset, the writer is shown none. Set to a number between 0 and 1, it is shown the
approved corrections whose question is at least that alike to the one asked, the closest first and 5 at most, in a
section of their own under the certified definitions and measures. How alike two questions are is the embedder's to
say, so the number is chosen for the embedder the store was built with, and chosen again if that changes. With bge-m3,
try `0.75` first: on a public benchmark, with Qwen2.5-Coder-32B in `instant` mode, it brought 5.3 more right answers
and 1.9 fewer wrong ones in a hundred ([what it did when measured](corrections.md#what-it-did-when-measured)). A lower
number shows more, and a correction for a question that only looks alike can mislead the writer.

### Reasoning before the SQL

`writer_reasoning`. With `none`, the writer replies with its JSON answer alone. With `before_sql`, it is asked to think
the question through step by step first, and the engine reads the JSON object its reply ends with. A reply cut off
before its answer counts as no answer, never as a guess. Reasoning costs output tokens and time on every call, and it
cannot be combined with `guided_sql`, which allows no text before the JSON.

### A plain prompt

`writer_rules`. With `full`, the writer's system prompt carries the engine's persona, its hard rules and its guidance
on coded values. With `none`, it keeps only the task, the instruction for declining and the reply format. The engine's
SQL decider enforces the hard rules either way, so leaving the text out changes what the model reads, not what the
engine allows to run.

### Prompt layout

`prompt_layout`. With `question_first`, the question and then its context go in the user message. With
`question_last`, the context comes first and the question after it, both in the user message. Either way the system
message holds the engine's instructions alone: the context is written by others (a catalog's comments, an earlier
turn's rows), so it never shares a message with them.

### Attempting rather than declining

`assertive_sql` tells the writer to attempt an answer instead of declining when it is unsure. It trades declines for
attempts, and some of those attempts are wrong; the decider and the verifier still check every statement.

### Guided decoding

`guided_sql` asks the server to hold the writer's reply to the answer's JSON schema with a non-empty `sql`, through
`response_format`. vLLM's structured output enforces the schema, so there the reply cannot be prose or malformed JSON.
Other OpenAI-compatible providers treat it as best effort, so a malformed reply is still possible there, and it is
declined. It leaves no room for reasoning before the answer.

### Repeatable sampling

`writer_temperature` sets the writer's sampling temperature. At 0 the writer takes its most likely words, so the same
question gets the same SQL run after run on a server that honours it. Unset, none is sent and the server's default
applies (0.7 for Qwen2.5). It is refused for a model that takes no temperature, such as GPT-5. `llm_seed` sends a
sampling seed on every call; vLLM honours it, and the hosted endpoint accepts it and ignores it. A mode set to more
than three candidates, as deep is, raises the writer's temperature to 0.7 for a candidate that repeats a strategy
("Several candidates"), so its answers at 0 repeat run after run only when `llm_seed` is set.

### Repair from feedback

Two loops, set per mode. The SQL decider checks every statement before it runs. When it refuses one, for example over
a column that does not exist, the writer is asked again with the reason, up to `plan_attempts` writer calls. Three
problems are a statement that would run and answer wrong: a logic error the linter recognises, a filter value the data
does not contain, and an aggregate over rows a join has multiplied. For those, the `corrector`, when on, makes one
targeted edit, and the decider checks the result again. When the database rejects a statement the decider passed, the
whole step runs again with the database's error, up to `max_attempts` times, and not once the mode's `budget_s` has
passed: each attempt runs under the statement timeout, so a repair started then could run a whole timeout past the
budget. Instant mode makes one attempt and has no corrector.

A third loop, off in every mode until a profile sets it, is for a statement that ran and returned no rows, or only an
empty value. With `empty_retries` above 0, the writer is asked again, told the result was empty and why the result
check would decline it, and asked to write the same statement again if "none" is the true answer. Each retry is one
more writer call and one more run, counted apart from `max_attempts`. Only the empty results the check would decline
are retried, unless `retry_answered_empties` is on, which retries one whose every filter value was found too, for a
wrong join or a filter on the wrong column. A retry that produces nothing to answer with, because the writer declines
or the database rejects it, leaves the result before it standing. Deep mode compares its candidates' results instead,
so both settings are refused there.

`repair_hints`, off in every mode until a profile sets it, changes what the writer is told, never what is checked.
A date part written as a function's unit the way another SQL dialect writes it (`TIMESTAMPDIFF(HOUR, a, b)`) is
refused as a unit, with this database's date arithmetic, where it is otherwise refused as a missing column. A
statement sent again unchanged after a refusal is told it repeated itself. A filter value that is not in its column
is named where it does appear, among the columns this caller may read. Deep mode never repairs its candidates from a
refusal, so the setting is refused there. It also asks the source more: once a statement's filter value is ruled out
of its column, the catalogue is asked which columns are computed, and the source whether other columns hold the
value, at most six probes a turn inside the same ten-second probe budget, and the decline the caller is shown names
where the value is.

### Several candidates

Deep mode writes several candidate statements with different strategies (`candidates`), runs them all and groups
them by their result. `min_agreement` is the share of candidates that must return the same result: below it, or when
some candidates fail to run, the question is declined as disagreement rather than answered with a pick. When
`writer_temperature` is set below 0.7, a candidate whose strategy an earlier candidate already used, which only a mode
set to more than three candidates has (deep's fourth and fifth of five), is sent 0.7, so it samples instead of
repeating that candidate's answer, and the agreement gate counts no copies. A candidate asked again under `short_vote =
"reask"` is sent 0.7 too. Every other candidate, every mode with one candidate, and the fallback to the single path are
sent the temperature as set. When no
candidate runs at all, deep mode falls back to the single path with its repairs, and that answer has no agreement
behind it. When the candidates do not already agree, the `judge`, a model call, picks among their distinct results;
without it, the most common result is taken. Both need more than one candidate.

`short_vote` says what a vote does about candidates that did not run. `decline`, every mode's value, leaves such a vote
to `min_agreement`, which declines it. `fallback` answers from the single path with its repairs instead, as when no
candidate runs; a vote every candidate ran in is still declined when it splits. Without `min_agreement` a short vote is
answered by the vote, and `fallback` changes nothing. `reask` first asks each candidate the model declined to write
once more, with its own strategy, a seed of its own and at least 0.7, then votes as `decline` does, with or without
`min_agreement`; a candidate a check refused or the source failed is not asked again, no candidate is asked again once
`budget_s` has passed, and none once a first-pass candidate found an undefined term. Each candidate's fate is recorded in order, a re-ask's after a `reask:` prefix.

### Checking the result

The verifier's level is set per mode by `verify`. At `sanity`, a deterministic check declines an empty or null result
unless every value it filters on is found in the data (`verify_sanity` turns that check off). A date needs no lookup
where the engine reads it one way. On DuckDB and Postgres that is an ISO date compared with a `DATE` column, or
starting a range or ending it exclusively on a timestamp column. On Oracle it is a `TO_DATE` with the format
`'YYYY-MM-DD'` or a `DATE` literal, starting a range or ending it exclusively on a `DATE` or `TIMESTAMP` column, since
an Oracle `DATE` holds a time of day; a bare date string there follows the session's date format, so it still declines.
mnemiq's Oracle adapter sets each session's calendar to Gregorian, since Oracle reads a `TO_DATE` in the session's
calendar. At `full`, the sanity
check runs first and then a model judges whether the result answers the question, declining below `verify_threshold`
confidence. In the technical report's replay of 437 BIRD mini-dev answers, the judge at 0.5 cut the wrong-answer rate
from 39.0% to 19.7% and cost 4.5 points of exact match. `verify_grounding` adds a check that every quoted phrase and
four-digit year in the question appears in the SQL. The judge runs on the chat model unless `verify_base_url` and
`verify_model` name another.

### Refusing risky SQL shapes

Checks in the SQL decider that refuse a statement before it runs. `guard_fanout` refuses an aggregate over rows a join
has multiplied, so a total cannot be counted twice, as a refusal the writer can repair. Unset, it is on when the
store's partitions were profiled. `guard_undefined_terms` refuses an answer that rests on a business term the writer
declared and no certified definition covers. It is off and not recommended: the writer declared ordinary words as
terms, and too many good questions were refused.

### Governed metrics

A metric defined once, certified or imported ([metrics.md](metrics.md)), can answer a question by its own definition
rather than by SQL the model writes. `metric_step`, per mode, turns this on: when a metric is in the question's context,
a short structured call picks the metric, a time window, filters, a breakdown, and a top N, the engine checks each
against what the metric declares and builds the SQL, and the decider decides it as any other. The same request gives the
same SQL every time, and the answer names the metric and whether it is certified. A question no metric fits takes the
writer path unchanged.

### The answer's form

The rows go out as soon as they are verified, before any sentence. `prose`, per mode, has a model call turn the rows
into sentences afterwards; off, the rows are the answer and no call is made. `answer_markdown` lets that sentence use
markdown lists and tables when the result has structure.

## Profile settings

The settings a profile may change: how a question is answered, never who may see what. **Worth trying** lists the
values a first sweep might try for a setting, spelled as a sweep config spells them: guidance, not measurements.
`-` marks a setting the sweep guide explains without offering, as for every plain parameter. The guide
(`mnemiq sweep guide`, [sweeps.md](sweeps.md#the-guide)) renders this reference as a page.

| Setting | Default | Technique | Worth trying | What it does |
|---|---|---|---|---|
| `llm_base_url` | unset | plain parameter | - | The chat model's OpenAI-compatible endpoint. A profile that moves it must name its own key variable. |
| `llm_model` | `"openai.gpt-5.5"` | plain parameter | - | The chat model's id. |
| `llm_seed` | unset | Repeatable sampling | `1` | A sampling seed sent on every call. Deep mode adds each candidate's index. |
| `llm_context_window` | unset | plain parameter | - | The chat server's context window in tokens, for a server that does not report it (Ollama). vLLM reports its own. |
| `llm_prompt_cut_check` | `true` | plain parameter | - | Refuses an answer when the server cut the prompt to fit its window without an error. Off only for a server whose token counts leave out cached tokens. |
| `llm_window_check` | `true` | plain parameter | - | At boot, warns when the longest prompt this store can produce, plus the reply, would not fit the server's window. A warning, never a refusal. |
| `card_style` | `"cards"` | Schema form | `"ddl"`, `"bare"` | `cards`, `ddl` or `bare`: what the writer is shown about each table. |
| `retrieval_k` | `24` | Schema retrieval | `16`, `36` | How many schema cards go into the writer's prompt. |
| `corrections_min_similarity` | unset | Approved corrections | - | How alike a corrected question must be to the one asked for its correction to be shown to the writer. Unset: none is. Refused in Superset mode. |
| `writer_reasoning` | `"none"` | Reasoning before the SQL | `"before_sql"` | `none`, or `before_sql` to let the writer reason before its JSON answer. |
| `writer_rules` | `"full"` | A plain prompt | `"none"` | `full` carries the engine's rule text in the writer's prompt; `none` leaves it out. |
| `prompt_layout` | `"question_first"` | Prompt layout | `"question_last"` | `question_first` or `question_last`: where the question sits in the writer's prompt. |
| `assertive_sql` | `false` | Attempting rather than declining | `true` | Tells the writer to attempt an answer instead of declining. |
| `guided_sql` | `false` | Guided decoding | `true` | Asks for the reply in the JSON schema with a non-empty `sql`: enforced by vLLM, best effort elsewhere. |
| `writer_temperature` | unset | Repeatable sampling | `0.0` | The writer's sampling temperature; unset sends none. |
| `guard_fanout` | unset | Refusing risky SQL shapes | `true`, `false` | Refuses an aggregate over rows a join multiplied. Unset: on when partitions were profiled. |
| `guard_undefined_terms` | `false` | Refusing risky SQL shapes | - | Refuses a business term with no certified definition. Not recommended. |
| `verify_sanity` | `true` | Checking the result | `false` | The deterministic check on empty and null results, in every mode that verifies. |
| `verify_grounding` | `false` | Checking the result | `true` | Declines when a quoted phrase or year in the question is missing from the SQL. |
| `verify_threshold` | `0.5` | Checking the result | `0.3`, `0.7` | The judge's confidence below which an answer is declined. |
| `verify_base_url` | unset | Checking the result | - | The judge's endpoint; unset uses the chat endpoint. |
| `verify_model` | unset | Checking the result | - | The judge's model; unset uses the chat model. |
| `metric_base_url` | unset | Governed metrics | - | The metric step's endpoint; unset uses the chat endpoint. |
| `metric_model` | unset | Governed metrics | - | The metric step's model; unset uses the chat model, as where a fine-tuned writer fills a structured reply poorly. |
| `answer_markdown` | `false` | The answer's form | - | Lets the sentence use markdown when the result has structure. |

## Per-mode settings

Each mode's own values. A profile changes them in its mode section; without a profiles file,
`MNEMIQ_MODE_SETTINGS` does.

| Setting | instant | thinking | deep | Technique | Worth trying | What it does |
|---|---|---|---|---|---|---|
| `card_style` | unset | unset | unset | Schema form | - | The schema form for this mode; unset uses the profile's `card_style`. |
| `candidates` | `1` | `1` | `5` | Several candidates | `3`, `5` | How many candidate statements to write and run. |
| `corrector` | `false` | `true` | `true` | Repair from feedback | `true`, `false` | One targeted edit for a statement the decider refuses as wrong but runnable. |
| `judge` | `false` | `false` | `true` | Several candidates | `true`, `false` | A model call picks among the candidates' results when they do not agree. |
| `min_agreement` | unset | unset | `0.6` | Several candidates | `0.4`, `0.8` | The share of candidates that must agree, or the question is declined; unset: no gate. When no candidate runs, the single path answers instead. |
| `budget_s` | `30.0` | `120.0` | `300.0` | plain parameter | - | A soft time budget in seconds. Nothing is cut off when it passes; the sentence is then written as an out-of-budget answer from the rows in hand. |
| `max_attempts` | `1` | `3` | `3` | Repair from feedback | `1`, `3` | Tries after the database rejects a statement. |
| `verify` | `"sanity"` | `"full"` | `"full"` | Checking the result | `"off"`, `"sanity"`, `"full"` | The verifier's level: `off`, `sanity` or `full`. |
| `plan_attempts` | `3` | `3` | `3` | Repair from feedback | `1`, `5` | Writer calls spent on statements the decider refuses (each deep candidate gets one). |
| `prose` | `true` | `true` | `true` | The answer's form | `false` | A model call turns the rows into sentences; off, the rows are the answer. |
| `empty_retries` | `0` | `0` | `0` | Repair from feedback | `1` | Writer calls an empty result may buy, the writer told it was empty and why. Refused on a mode with several candidates. |
| `retry_answered_empties` | `false` | `false` | `false` | Repair from feedback | `true` | Also retries an empty result whose every filter value was found. Needs `empty_retries` above 0. |
| `repair_hints` | `false` | `false` | `false` | Repair from feedback | `true` | Refusals and declined empty results name the likely fix: a date unit written as another SQL dialect writes it, a query sent again unchanged, a value found in another column. Refused on a mode with several candidates. |
| `metric_step` | `false` | `false` | `false` | Governed metrics | `true` | When a metric is in the question's context, a short structured call picks the metric and its slots, and the engine builds the SQL from the metric's own definition; a question no metric fits takes the writer path. See [metrics.md](metrics.md). |
| `short_vote` | `"decline"` | `"decline"` | `"decline"` | Several candidates | `"fallback"`, `"reask"` | What a vote does about candidates that did not run: `decline` (left to `min_agreement`), `fallback` (the single path answers where the gate would decline) or `reask` (each candidate the model declined is asked once more, with or without a gate) ([Several candidates](#several-candidates)). Refused on a mode with one candidate. |

## Deployment settings

Settings no profile may change: who may see what, where the data lives, and how the deployment runs. They are set in
the environment.

### Access, identity and the network

| Setting | Default | What it does |
|---|---|---|
| `local_only` | `false` | Refuses to start if a chat, embedding, judge or Verity endpoint would leave this machine or network, or a DuckDB extension it loads is not already on disk. |
| `authz_path` | unset | The access policy's JSON file: which roles may see which tables, rows and columns. See [access-policy.md](access-policy.md). |
| `write_enabled` | `false` | Attaches the source read-write, for governed writes. Through DuckDB, a PostgreSQL table with partitions takes no UPDATE, DELETE or upsert that updates (`ON CONFLICT ... DO UPDATE`, `INSERT OR REPLACE`); a table other tables inherit from, and a foreign table, take none of those and no other upsert either; a view or materialized view takes no write but a plain INSERT into a view whose INSTEAD OF INSERT trigger takes it; a table with an INSERT rule takes no INSERT and no upsert, and one with an UPDATE rule no upsert. A `MERGE`, which is never a governed write, is refused wherever an upsert that updates is. DuckDB changes a row by its place in the table storing it, finds an upsert's keys among a parent's children too, and adds rows by COPY, which applies no rule, so such a write may change, add or skip other rows than PostgreSQL would for the same statement, or fail; and PostgreSQL refuses an upsert on a table with an UPDATE rule, where through DuckDB the upsert would run. A plain INSERT into a partitioned, parent or foreign table with no INSERT rule is accepted, and so is every write to a partition or child table named directly that has no partitions or children of its own and is not a foreign table, but for what a rule of its own refuses. Each write asks PostgreSQL's catalogue what its table is first, so where the catalogue cannot be read -- a role refused `pg_class`, `pg_namespace`, `pg_inherits`, `pg_trigger` or `pg_rewrite` -- every write through DuckDB is refused. |
| `principal` | unset | The identity's principal id, for the MCP server run on its own. |
| `roles` | unset | The identity's roles, comma-separated, for the MCP server run on its own. |
| `tenant` | unset | The identity's tenant id, for the MCP server run on its own. With a token verifier configured it is required, and every verified token must carry this tenant; `*` accepts any. |

### Identity from tokens

With `oidc_issuer` set, the HTTP API, and MCP over HTTP at `/mcp`, take each request's identity from its own
verified token, and the `principal` and `roles` above are never used. A tenant is always named: `tenant` is required
once any verifier is configured, and every token must carry it, or `*` accepts any. Roles come from the token's roles
claim when it has one, and from the identity map when it has none. A token's groups grant nothing unless the map
names them or `oidc_groups_claim` opts in. Every setting here that a door cannot enforce stops the server at startup,
with a message naming the setting to change. A token needs the `db.read` scope on every `/v1` route and on
`/openai/v1`, and is refused with a 403 without it, so the client that signs users in to the workbench, and Open
WebUI's own client when it forwards each user's token, must request that scope. Open WebUI's signed user header
carries no scopes and is not asked for one: what its users may read comes from their roles in the identity map
alone. An Open WebUI user with no rule in the map is not refused: they are offered only the profiles open to every
role (with no profiles file, the default alone) and asked with no roles, so they read only what the grants give a
caller with no roles, and each question still reaches the engine and its model. On MCP, `db.read` gates `db_read` and `get_schema`, and `db.write` gates `db_write`. A scope only
narrows: what a token may read is still its roles' grants.

**Sign out through the identity provider.** Behind oauth2-proxy, the workbench's Sign out goes to the proxy's own
sign-out, which ends the proxy's session and asks the identity provider to end the user's. When the proxy cannot load
the session at that moment, the provider's session survives, and the next visit signs the same user straight back in.
With `oidc_end_session_url` set, `/v1/whoami` tells a verified caller where the provider's end-session page is, and
Sign out sends the browser on to it, which returns it to the workbench's root. A caller the door verifies but refuses
on `/v1` gets it too, so they can sign out and switch accounts. A 403 for another tenant or a token without `db.read`
has the body `{"detail": "<reason>", "end_session_url": "<the URL>"}`, with `null` when the setting is unset. A 401,
for a caller nobody has verified, is unchanged and names it nowhere. The provider's session then ends either
way; the provider asks the user to confirm only when the proxy could not end it. Three things must be in place.
Without the first, Sign out quietly stops short of the provider. Without either of the others, the user is left on the
provider's error page:

- **The provider's host in oauth2-proxy's `--whitelist-domain`, as the browser sends it**: lowercase, with a port
  only when the URL names one other than its scheme's default, since a browser drops `:443` from an https URL.
  Without it the proxy drops the redirect, logging `Rejecting invalid redirect … domain / port not in whitelist`, and
  sends the browser to its own default page instead, so Sign out is the proxy's alone.
- **The workbench's root, exactly (for example `https://mnemiq.example/`), among the client's valid post-logout
  redirect URIs**, not a wildcard. Without it, Keycloak shows `Invalid redirect uri` instead of returning to the
  workbench.
- **The proxy client's `client_id` in the URL.** Keycloak needs it, or an ID token, which the workbench never holds.
  Without it, Keycloak shows `Missing parameters: id_token_hint`.

In the last two cases, the provider's session has still ended if the proxy has a `backendLogoutURL`, as the
[example](../examples/open-webui/oauth2-proxy.yaml) does, so the next visit asks for a password: the error page is a
dead end, not a session left open.

**Write the URL as the browser sends it.** A browser lowercases a host, drops a default port, removes a leading zero
from a port and rewrites an IP address into its own form, so the check accepts only a URL it would leave unchanged.
What a refusal costs, by case:

- **An uppercase host** is the same host to the browser: lowercase this setting, and the whitelist entry if it was
  written the same way.
- **A default port (`:443`, `:80`) or a port with a leading zero:** drop or rewrite it in this setting, and in the
  whitelist entry if it was written the same way.
- **An IP address other than `127.0.0.1` or `[::1]`, or an internationalised host:** give the provider a hostname,
  and move the issuer, the cookie host, the whitelist entry and this setting to it together.

**The OpenAI-compatible endpoint.** [Open WebUI](open-webui.md) sets it up end to end. `GET /openai/v1/models` and `POST /openai/v1/chat/completions` serve Open WebUI,
or any OpenAI client, each request as its own verified caller, with one model per profile that caller may pick. They
are served only where the endpoint can verify a caller of its own: `openwebui_jwt_secret` (Open WebUI's signed user
header) or `openwebui_audience` (a provider token for this endpoint). Otherwise every path under `/openai/v1` answers
404, and a startup line says why. Every request must carry the header `openwebui_task_header` names: Open WebUI fills
it from `{{TASK}}`, empty for a question, and a request whose value is not empty is a background task, such as a
title, answered empty without asking the engine. The question is the last user message's text, and
`reasoning_effort` picks the mode: `low` instant, `medium` thinking, `high` deep.

| Setting | Default | What it does |
|---|---|---|
| `oidc_issuer` | unset | The identity provider whose tokens the HTTP API and MCP over HTTP verify, matched exactly against the token's `iss`. Unset, the settings identity above serves every caller. |
| `oidc_audience` | unset | The `aud` a token must carry on `/v1` and on MCP. Under `mcp_transport = "http"` it is the MCP door's own URL, `https://<host>/mcp`. |
| `oidc_jwks_url` | unset | Where the provider's signing keys are fetched. Unset, it is `<issuer>/protocol/openid-connect/certs`. |
| `oidc_jwks_file` | unset | A JWKS file read instead of fetching the keys, for a deployment that may not reach the provider. |
| `oidc_tenant_claim` | `"tenant"` | The token claim holding the caller's tenant. |
| `oidc_roles_claim` | `"realm_access.roles"` | The dotted path of the token's roles claim. A token without it takes its roles from the identity map. |
| `oidc_groups_claim` | unset | Opt-in: passes this claim's groups through as the identity's groups, for a provider whose groups only administrators control. Unset, a token's groups grant nothing except through the identity map. |
| `oidc_leeway_s` | `30.0` | Clock leeway, in seconds, on a token's `exp`, `nbf` and `iat`. |
| `oidc_end_session_url` | unset | The identity provider's end-session URL, as the browser reaches it, with the sign-in proxy client's `client_id` where the provider needs it. Set, the workbench's Sign out ends there, through the proxy's `rd`, so the provider's session ends even when the proxy cannot end it. Unset, Sign out is the proxy's alone. https, or http only for `127.0.0.1`, `[::1]`, `localhost` or a name under `.localhost`; its host a lowercase hostname whose last label starts with a letter (no `xn--` label), or `127.0.0.1` or `[::1]`; a port only when it is not the scheme's default, written without a leading zero; printable ASCII with no backslash; it needs `oidc_issuer`, and it must not carry `post_logout_redirect_uri`, which the workbench adds. |
| `openwebui_audience` | unset | The `aud` an identity provider's token must carry on Open WebUI's endpoint, distinct from `oidc_audience`. The token needs the `db.read` scope there too. Unset, that endpoint accepts no Bearer token. |
| `openwebui_jwt_secret` | unset | Turns on Open WebUI's signed user header: the HS256 secret it shares with Open WebUI, at least 32 bytes. |
| `openwebui_jwt_header` | `"X-OpenWebUI-User-Jwt"` | The header carrying Open WebUI's signed user token. |
| `openwebui_jwt_max_lifetime_s` | `300` | The longest lifetime, `exp` minus `iat`, accepted on Open WebUI's signed user token. |
| `openwebui_user_headers` | `"X-OpenWebUI-User-Id,X-OpenWebUI-User-Email,X-OpenWebUI-User-Name,X-OpenWebUI-User-Role"` | Open WebUI's unsigned user headers. A request carrying any of them is refused once an issuer is configured. |
| `openwebui_connection_key_header` | unset | The custom header on mnemiq's Open WebUI connection that carries the connection key. |
| `openwebui_connection_key` | unset | The connection key, at least 32 bytes, which tells mnemiq a request came through its own Open WebUI connection. Required with the signed user header. |
| `openwebui_task_header` | `"X-Mnemiq-Task"` | The custom header on mnemiq's Open WebUI connection that carries `{{TASK}}`. Every `/openai/v1` request must carry it, empty for a chat turn; a request whose value is not empty is a background task, such as title generation, and gets an empty completion without reaching the engine. It must be a header of its own. |
| `identity_map_path` | unset | A JSON file mapping each issuer's subjects, groups and verified emails to roles, for tokens that carry no roles claim. |
| `mcp_transport` | `"stdio"` | `stdio` runs the MCP server for one local caller. `http` serves it at `/mcp` on the HTTP API, each request judged by its own token. |

### The data source

| Setting | Default | What it does |
|---|---|---|
| `pg_dsn` | unset | A Postgres source's connection string. |
| `pg_pool_max` | unset | The most calls running at once on each Postgres source attached through DuckDB, and the most connections its pool keeps open between calls. Unset: 90 ÷ (1 + DuckDB's threads, counted up to 8), rounded down and at most 12 -- 12 at 6 threads or fewer, 11 at 7, 10 at 8 or more. A call waits to be let in no longer than its own time limit -- a statement's run, a value probe's -- and a call without one (a catalogue read, a proof, a write) no longer than the statement time limit. A call still waiting is answered as the source not answering, and a write is not sent. A call cut off at its own limit after waiting at least half of it is answered as the source not answering too, not told its query was too slow. In a federation with a Postgres source every call waits its turn this way, calls to its other sources too. A call let in waits for no other call's connection; how many connections that makes is below the table. |
| `oracle_user` | unset | An Oracle source's user. |
| `oracle_password` | unset | An Oracle source's password. |
| `oracle_config_dir` | unset | The directory holding `tnsnames.ora` and, for a TLS target, the wallet. See [oracle-deployment.md](oracle-deployment.md). |
| `oracle_wallet_password` | unset | The password for the wallet's `ewallet.pem`. |
| `oracle_pool_max` | `4` | The most pooled Oracle connections; more requests than this wait for one. |
| `oracle_acquire_timeout_s` | `10.0` | Seconds a request waits for a pooled Oracle connection before failing. |
| `oracle_probe_timeout_s` | `30.0` | Seconds allowed for the statements the engine runs about itself (checks, not data queries); 0 turns the limit off. |
| `oracle_read_only_ttl_s` | `300.0` | Seconds a read-only verdict stands before the engine checks the database's open mode again; 0 never checks again. |
| `sources_path` | unset | A JSON manifest of several sources, for a federated store. |
| `source_id` | `"acme"` | The source's id when there is one. |
| `superset_mcp_url` | unset | Superset's MCP service. Set, the deployment runs in Superset mode: every query goes through Superset as the signed-in Superset user, and mnemiq holds no database credential of its own. http or https, with a host and no user name, password, query or fragment; http to a host other than this machine starts with a warning. It needs `oidc_issuer`, and refuses `mcp_transport = "http"`, Open WebUI's doors, `write_enabled`, `sources_path`, `authz_path`, `enrich_facts`, `enrich_examples` and a `default_mode` of `deep`, which it does not offer. See [superset.md](superset.md). |
| `superset_database_id` | unset | In Superset mode, the id of the Superset database mnemiq answers from. Required with `superset_mcp_url`, and refused without it. |
| `superset_schema` | `"public"` | In Superset mode, the schema mnemiq reads in that database, its name as Superset shows it, case included: on PostgreSQL the name as stored (`Sales` and `sales` are two schemas), on Oracle a name stored in upper case shown in lower case (`SHOP` as `shop`): letters, digits and `_`, not starting with a digit. |
| `superset_currency` | `"USD"` | In Superset mode, the ISO 4217 code (`USD`, `EUR`) a currency measure is shown in: three capital letters, never a symbol, since Superset's renderer drops a symbol that is not a code. |
| `MNEMIQ_SUPERSET_SERVICE_KEY_FILE` | unset | Not a server setting: `mnemiq enrich` and `mnemiq refresh` read it in Superset mode, and nothing else does. The file holding the API key of the Superset user enrichment reads the source as: a regular file that grants its group and others nothing (for example `chmod 600`; `0400` passes too), at most 64 KiB, holding one key. See [superset.md](superset.md#the-service-key). |

**What mnemiq reads of a DuckDB file.** `"trust_views": true` in a DuckDB file's entry of the manifest at
`MNEMIQ_SOURCES_PATH` has mnemiq read the views the file keeps, the macros it keeps, and what either reads beside the
file: other files, addresses, DuckDB's extensions. Without it, mnemiq reads the file's plain tables and nothing else. A
view or a macro of the file runs as mnemiq, so set it only where you trust everybody who can change the file: they can
then have mnemiq read any file and address mnemiq itself can read, and see the statements of other people who ask.

```json
[{"id": "sales", "kind": "duckdb", "target": "/srv/sales.duckdb", "catalog": "src",
  "schema": "main", "trust_views": true}]
```

Without it, mnemiq's connection to the file opens no other file but DuckDB's own temporary ones and no other address,
and loads no DuckDB extension, so a function of one that is not built in (`excel`'s `text`, `inet`'s `host`) does not
answer. mnemiq turns these off once the file is attached. Attaching a file at an address, or one that needs an extension
to be opened, still opens that address, and loads that extension, which DuckDB may download. The views are not enriched
and not listed, and neither is a table that may call a macro of the file as it is read or written: one with a default, a
check, a generated column or an index, where the name of a macro stands anywhere in its definition. mnemiq names what it
leaves out in its log as it opens the file, the first 20 and how many more, and `trust_views` brings the tables back
with the views. A question that uses one, from a snapshot made earlier, is told why. Beside a view or a macro,
`SHOW TABLES`, `information_schema` and DuckDB's other lists, its functions that read one (`pg_get_viewdef`), and those
that take a query as a text (`query`, `query_table`, `json_serialize_plan`), are refused too. So is a `WITH` that has
the name of a view, of a table left out or of one of those lists (`tables`, `columns`), which the model is asked to name
otherwise. A file that keeps a macro named as one of DuckDB's own functions (`max`), in the schema in use or in `main`,
is not opened: DuckDB would call the macro in place of its own, so rename it. Instead of trusting the file, you can keep
the result of a view in a plain table of it (`CREATE TABLE ... AS SELECT ...`). After either, run `mnemiq enrich` and
`mnemiq build` again.

An access policy that mentions a view of the file, or a table left out with it, has to change too, or the file be
trusted: mnemiq refuses rather than answer without a row filter. A filter that reads one refuses each question on the
table it filters. A filter set for one refuses every question of its role, on plain tables too, once the source is
enriched and built without it.

**Connections to a Postgres source attached through DuckDB.** A call let in takes a connection the source's pool holds
free, or opens one of its own; one beyond `pg_pool_max` is closed when the call holding it ends. A scan of a large
table, one of 2,000 pages or more (about 16 MB) by the server's statistics, also runs on connections the pool opens
while it holds fewer than `pg_pool_max`, and a statement that reads the source more than once opens one more connection
for each scan of a large table in it. So each attachment of the source holds at most

    pg_pool_max × (2 + k) − 1

connections to it, k being the most scans of large tables in one statement that reads the source more than once (0
otherwise); a statement reading one large table twice counts two. The default keeps `pg_pool_max` × (1 + t) within 90, t
being DuckDB's threads counted up to 8, so for every statement with fewer than t scans of large tables (7 at most) the
bound stays within 90: PostgreSQL's default `max_connections` of 100 leaves 97 to a role that is not a superuser.
DuckDB's threads are the machine's logical CPUs, or its container's CPU limit. A machine with more than 8 threads gets
10, as one with 8 does, so there a statement with 8 or more scans of large tables can take more than 90 connections: set
`pg_pool_max` lower where such statements run. The bound is for one attachment of one source: a running server or MCP
process holds one, while an enrichment run can hold more than one at once, and sources that share a server, in one
federation or across processes, add up their connections there; set `pg_pool_max` lower where they do, or where the
server allows fewer connections. Each new connection waits for the server to accept it no longer than the statement time
limit (libpq's `connect_timeout`, which waits at least 2 s, for each address it tries; a shorter one of your own is
kept). A source named by a connection service takes it from the service: put `connect_timeout` there. A call that needs
a new connection when the server has none left, a statement already running among them, is answered as the source not
answering. A write that finds no connection before it is sent is not sent, and the caller is told the source did not
answer and may send it again. A write is one transaction, rolled back whole if it fails before it commits, so one whose
scan finds no connection while it runs is not applied; but it had been sent, so the caller is told to check before
sending it again: what it set off outside its transaction, a trigger's call out or a sequence's advance, may have
happened.

**Every connection to a Postgres source attached through DuckDB searches `pg_catalog` first**, whatever search path the
database, the role or the connection's options set, so a function or operator that `pg_catalog` and another schema
both define for the same argument types, and a type both define, resolves to `pg_catalog`'s, in DuckDB's own reads of
the source's catalogue as in the statements it sends. The connection's own temporary schema comes right after
`pg_catalog`: a path that does not name it has PostgreSQL search it first of all for a type or a table, so a temporary
type named like one of `pg_catalog`'s would take its name. Before it attaches the source, mnemiq reads on a connection
of its own the search path a connection gets, and sets it again with `pg_catalog` and the temporary schema (`pg_temp`)
in front as a startup option, after the connection's own options, so every other schema on the path stays where it was
relative to the others. Those options are the DSN's `options`, or `PGOPTIONS`; for a source named by a connection
service (`service=` or `PGSERVICE`) with no `options` in its DSN, the options libpq applied for the service, read on
that connection and carried verbatim, so the service keeps its own settings and is bounded at the statement time limit
as any DSN with options is. A source whose search path cannot be read, because the source refuses or does not answer
that connection, a service whose options cannot be read, because the service file does not define it or the source
refuses or does not answer that connection, and a DSN naming a `servicefile`, which mnemiq cannot read, are declined
when mnemiq starts, with a message saying which (name the file with `PGSERVICEFILE` instead): attached without its
path, a source's connections would search `pg_catalog` and the temporary schema alone, in place of the schemas its path
names.

**DuckDB's secrets are not kept in a Postgres source.** DuckDB can keep the secrets it connects by in a table of a
PostgreSQL database (its ATTACH option `SECRET_STORAGE_TABLE`, a table named `duckdb_secrets` unless told otherwise).
mnemiq attaches every Postgres source without one, alone or in a federation: such a table is read as any other table of
the source, and no secret in it is used. Put what a connection needs in that source's own connection string. Nor does
mnemiq connect to a Postgres source by a secret DuckDB keeps on the machine mnemiq runs on. The one for PostgreSQL that
has no name is what DuckDB connects by wherever no secret is named: where it sets something a source's connection string
does not (`hostaddr` or `sslmode`, say), mnemiq does not start, and its message names the settings. (Its `options` do not
count, nor its `connect_timeout` where mnemiq sets one: mnemiq's own take their place.) Put in the string what the source
needs of the secret, or drop the secret in DuckDB (`DROP PERSISTENT SECRET __default_postgres`). Nor does mnemiq start
with a Postgres source while DuckDB cannot read a file it keeps a secret in. The message names the folder and gives
DuckDB's own words, which name the file for most faults; mnemiq needs none of the files there.

**DuckDB sends a Postgres source no filter.** DuckDB's PostgreSQL scanner can send PostgreSQL the filter of a read
(`WHERE "vc" = 'a'`, `IN`, a LIKE's prefix), and PostgreSQL would resolve its operators on the connection's search path,
where an exact match of the argument types anywhere on the path comes before a builtin that converts a value,
`pg_catalog` searched first or not. So mnemiq turns DuckDB's `pg_experimental_filter_pushdown` off for every Postgres
source it attaches, alone or in a federation, read-only or writable, before the source is attached and before a
local-only deployment locks DuckDB's configuration. None of a read's filters then reaches PostgreSQL, and DuckDB
filters the rows itself. (The range of row positions (ctid) a scan reads its part of a table by, for any table whose
statistics count a page, is not one of them: it is compared by `pg_catalog`'s own operators.) So a row the read's
filter excludes is still read, and each column the read takes from it must decode: a read that answered with the
filter sent can fail instead, as one taking an array column does where a row its filter excludes holds an array with
another number of dimensions than DuckDB reads the column with. And a filtered read copies every row of the table it
reads unless it stops early, at a `LIMIT`; a read DuckDB answers without reading the table, as with a constant false
filter or `LIMIT 0`, copies nothing. Measured on PostgreSQL 16 on one machine, a read of one row in a hundred of
a 2,600,000-row table (19,118 pages) copied all 2,600,000 rows in 0.26 s, where with the filter sent it copied 26,000
in 0.03 s. A DuckDB that refuses the setting, or does not show it off once set, has the source declined when mnemiq
starts, before any connection to it is made.

**DuckDB reads some Postgres column types through a cast, and mnemiq checks before each statement that no other role
could supply that cast.** DuckDB's PostgreSQL scanner reads a column of a type it has no reading of its own as text,
through a cast PostgreSQL resolves on the server (`"c"::VARCHAR`, or `::VARCHAR[]` for an array), and PostgreSQL looks
that cast up from the column's type with its domains stripped, and from an array's element likewise. The owner of a type
can create a cast from it, which then runs for every row read, with the rights of the role mnemiq connects as. So before
each statement it sends through DuckDB to an attached Postgres source, alone or in a federation, read-only or writable,
mnemiq reads the columns each of the statement's scans reads, from any clause, from DuckDB's own plan, and each one's
type from the source's catalogue as it is then. A column DuckDB reads as it is, with no cast -- one of an enum or
composite type, or an array of one, and one of most built-in types (`integer`, `text`, `numeric`, `timestamp`, `uuid`,
`bytea` and more) or an array of most of those (`integer[]`, `varchar[]`, `numeric[]` and more), its type's name
beginning with no underscore (an array's being an underscore followed by its element type's name, which begins with
none), an enum holding a label and a composite an attribute, and DuckDB's record of the column agreeing -- is read
whoever owns its type: by that record DuckDB sends it as it is, so PostgreSQL resolves no cast for it; or, for a column
DuckDB recorded while it was of a type DuckDB casts, DuckDB sends that cast still, and PostgreSQL resolves none either,
the column being of the type cast to (`varchar` or `varchar[]`), or resolves its own cast from the column's text type to
`varchar`, made with the cluster, which DROP CAST refuses and CREATE CAST cannot make a second of. DuckDB records a
`json` or `jsonb` column, an array of one, and an array of `text` or of `char(n)`, exactly as it records a column it
reads through a cast, so its record cannot show that it reads one as it is; and PostgreSQL has no cast of its own from
those types to `varchar` or `varchar[]`: mnemiq checks such a column as one read through a cast, and so it checks a
column of an enum or composite type, or an array of one, whose type is named otherwise or holds no label or attribute
(an enum of no label, a composite of no attribute or of dropped ones only, the row type of a table or view of no
column). Any other column it reads through a cast, and mnemiq refuses the statement, naming the table and the column,
where the column's type, a type it is made from, or a type DuckDB casts a column to (`varchar`, `varchar[]`) belongs to
a role other than a superuser (or to a superuser that a role other than a superuser is a member of, directly or through
other roles), since the owner of either type can create a cast between them; or where the conversion PostgreSQL resolves
for a cast DuckDB may send runs a function mnemiq does not trust (the test [Superset mode](superset.md) and the direct
PostgreSQL adapter apply to the code a statement runs unnamed): the cast from the column's type to `varchar`, and the
one to `varchar[]` (whose elements PostgreSQL converts one by one where no cast between the two array types exists),
both for every column whatever DuckDB's record of it says; or, where there is no cast, the output functions of the
column's type and of the types it is made from, which PostgreSQL's conversion to text in its place runs (counted for
`varchar[]` too, which PostgreSQL converts to by text only from a string type, refusing the cast otherwise and running
nothing: there, a refusal mnemiq need not make). So a column is refused where the conversion to either type runs such a
function, though DuckDB would send it the other. DuckDB's scanner casts a column to those two types alone (its one cast
to `bytea` is of a literal, in a filter it sends the source only with filter pushdown on, which mnemiq turns off): a
cast to any other type runs for no read, and does not decide one. In practice that refuses a column whose type is a
domain over an ordinary role's enum, composite, range or array, an ordinary role's range or multirange, an array of an
ordinary role's domain or range, and a column of an ordinary role's enum or composite type, or an array of one, whose
type is named otherwise than above or holds no label or attribute. A column of an ordinary role's enum or composite
type, or an array of one, named so and holding a label or an attribute stays readable; so do the columns of built-in
types read as they are, as above (not `json`, `jsonb` or the arrays of `text` and `char(n)`), whoever can act as their
owner, and the other built-in types, types of trusted extensions, and a role's domain over a built-in type -- those
refused where a role other than a superuser is a member of the superuser that owns them. DuckDB records each column's
type when it first reads the source's catalogue; where it recorded a column of one of those enum or composite types, or
of one of the built-in types it reads as they are, as another type, or one of a type it reads as text, most domains say,
as anything else, or holds no record of a table the source holds under a name the statement reads, or none of a column
of one, added or renamed since, mnemiq has it read
the catalogue again before the statement and checks once more, so such a column is read by the type the source had at
that check. The same goes for three changes that leave a column its type: a `numeric` given other digits, in an array
too, an enum given other labels, and a composite given other fields, by their names, their order, their number and the
types DuckDB records them as. The table an `INSERT`, an `UPDATE` or an upsert writes values to is compared too, since
DuckDB makes a value of the type it recorded before it sends it; a column a statement only writes is refused where
DuckDB's record of it is not the source's even once the catalogue is read again, as where the table keeps changing, for
the digits of a `numeric` (below), and for nothing else. A statement that itself names a field just added or renamed, or
writes a constant that only the new type takes (an enum's new label, say), can fail in DuckDB before mnemiq compares
anything, with DuckDB's own error, until another statement reads the column. A column's type, a `numeric`'s digits with
it, stays as it was compared until the statement has run, as a change of it waits (below); what an enum or a composite
is made of does not, so change such a type while mnemiq sends nothing, or restart mnemiq after it: it then reads the
source's types afresh. Some columns DuckDB could not read right even from a fresh record, and a statement that reads one
is refused, naming it: a `numeric` of digits DuckDB has no decimal for, a precision of 38 or less with a scale below 0
or above the precision, `numeric(2,5)` say (a wider one is read as a double); a composite of types more than 100 deep
within one another; and a column whose type, or a field's, DuckDB takes for another. DuckDB looks a type up by its name
in lower case, and takes a name that begins with an underscore for an array of the rest, so it can confuse two types.
For each, read a view that converts the column, of a name no other table has in any schema or attached source (below).
Convert such a `numeric` to its own scale and a precision above it, 38 at most (`numeric(6,5)` for a `numeric(2,5)`,
`numeric(38,38)` for a `numeric(37,38)`), or give the column that precision itself, and one of a scale below 0 to scale
0 and as many digits more (`numeric(5,0)` for a `numeric(3,-2)`). A smaller scale rounds its numbers, and a precision
that passes 38 has them read as doubles, to some 15 digits. mnemiq used to read most columns whose scale is above the
precision. DuckDB has no such decimal, and some answers over such a column could differ from PostgreSQL's, so a
statement that uses one is refused now, a `SELECT *` of its table included; enrichment lists the column with no counts,
or leaves out its table where that has no other column. A write that gives such a `numeric` a value is refused too,
naming it, or with DuckDB's own error for a constant, since DuckDB would write its numbers as others or fail; leave the
column out, and the table's other columns are written. An `INSERT` that does not list its columns gives every column a
value, and so does `DEFAULT VALUES`. DuckDB cannot plan every statement over a column it records with a scale above the
precision (it records most scales below 0 as one). So before DuckDB plans a statement as it will run it, an `EXPLAIN`
included, mnemiq has it plan the statement with its optimiser off, and refuses it there, naming the column, where it
names such a column or gives it a value; where the statement does not spell the column (a `NATURAL JOIN`), it can name
the table alone. That holds of a column a subquery's `*` names and the rest of the statement leaves out, too; a
statement that names no such column is sent. DuckDB cannot plan every `ASOF JOIN` with its optimiser off, so mnemiq has
it plan a plain `JOIN` of the same tables there, which names the same columns. Where DuckDB does not read the statement
so (a type called `asof` before a `JOIN`, say), and for a `MERGE` with a `WHEN NOT MATCHED BY SOURCE`, which it cannot
plan with its optimiser off either, the statement goes on to the plan it is run by where it names no table that has such
a column, the `MERGE` only as the first statement of its call, and is refused, naming the column or the
table, where it names one. A name is looked for in the statement's strings too, so a value spelled as such a table's
name has it refused. In a federation, a write to a table that has such a column is not sent while any attached
PostgreSQL source does not answer. Where the source has given the column other digits since DuckDB recorded it, DuckDB
reads the catalogue again and the statement goes on. Some statements over such a column DuckDB fails to plan by an
internal error: mnemiq refuses each in the words above, or, where the source has other digits by now, once, saying to
send it again. A column refused for its types' names can stay refused once they are told apart, until mnemiq is
restarted. DuckDB's plan names a table without its schema, so mnemiq judges every table of a name the statement reads: a
column of a table of that name in another schema, or in another attached source, can have the statement refused, and one
in another schema can have enrichment leave the statement's own table out of the model. mnemiq has DuckDB read a
source's catalogue again only while no call of the same adapter is between the check of a statement and DuckDB's start
on the statement itself: each statement is checked and sent with a hold on DuckDB's record, kept until DuckDB has bound
the statement and its first rows are ready -- for an aggregate, a sort, a write or a read that finds few rows, until it
has run -- and such a read waits for every hold to end, holding back the calls that come after it: so a write that waits
for a row another session has changed, or for a table on which one makes an index, can hold up a call that has to have a
source's catalogue read again, and those after it; a call that must have the catalogue read again gives up its own hold,
and every lock it holds on a source, first; it has DuckDB make the new record, and compares it, while no other call has
a hold, and then checks its statement from the start. A call has such a hold while it is set up too, and mnemiq's own
reads of a source's catalogue have one. A statement other than a read, a write of rows or an `EXPLAIN` (a `CALL`, a DDL
statement, a `SET`) is checked and sent alone the same way. A string of several statements is one hold, from the check
of its first to the start of its last, and alone throughout where one of them has to be. A call waits for that no longer
than its own time limit, or, without one, the statement time limit in all, as it waits to be let in; one still waiting
then is answered as the source not answering, and its statement is not sent, and a call cut off at its own limit after
waiting at least half of it, to be let in and for such holds together, is answered so too. Nor is a turn's statement
after its first sent once the turn's budget runs out while it waits, and such a turn sends none of the check's
statements either. A statement mnemiq cannot check this way is refused too: one whose plan cannot be read (a `CREATE
TABLE ... AS` on the source or a `postgres_query`, say, and its `EXPLAIN`), or the types of the columns it reads (of a
table whose name holds a backslash, say), and an `EXPLAIN ANALYZE`. Where a source a write names, and reads no column
of, by the names of its tables, does not answer the check about the table written, the write is sent with nothing
compared, or refused, for a table there, a warning in the log says so, and what the others answer still counts; where it
reads a column of that source, it is not sent. Each such source is waited for in turn, no longer than its statement time
limit, or what is left of the call's own. Nothing is compared, or refused, for writing a table whose name no such
statement can hold (one with a backslash, say) either. In a federation, only the attached sources that DuckDB's own
record shows holding a table of a name the statement reads, and those a write names, are sent the check's statements;
DuckDB's reading again is of every attached PostgreSQL source. DuckDB opens every attached source for that record,
though: while one of them cannot be reached, a statement that reads a table of another, a `count(*)` included, is not
sent, and is answered as the source not answering. Each statement of mnemiq's reads of a source's catalogue for the
check is ended by the source once it has run what was left of the call's time limit as its read began, where that comes
before the statement timeout the source was attached under: the source's own where it was tighter than the statement
time limit, as read when mnemiq attached the source -- a role's, a database's, or an operator's own `-c
statement_timeout` in the connection's options; otherwise the statement time limit, even where an operator's own option
then sets a looser one or, where mnemiq could not read the source's limit, any other; and the call's time limit alone
with no statement time limit set. The connection's own statement timeout holds for everything else the call sends.
DuckDB's record of every PostgreSQL source holds that source's own system views and tables too (those of
`information_schema` and `pg_catalog`), so a statement reading a table named like one of them, `columns` say, has the
catalogue of every attached PostgreSQL source read. For each statement, the check sends each source it reads one
catalogue statement, one more where a function the conversion of a column runs must be checked, and one more where a
column it reads, or any column of a table it writes values to, is of an enum or a composite; where DuckDB's record is
not the source's, it has DuckDB read the source's catalogue again, which takes longer the larger the catalogue, and then
sends those statements twice more, first with no lock held on a source and then under the call's locks (below; a later
statement of a string is checked again where it stands, once), with one that shows whether the source is changed again
before the next (a type DuckDB records otherwise than the source has it even then, `line`, `lseg`, `path`, `box`,
`polygon` and `circle` among them, costs two or three such readings when it is first met, and none after, for up to
1,000 such types at once); and in a call with a time limit of its own, one short `SET` right before each of its own
catalogue statements (a second where the first was slow to come back) and one right after. The statement that takes the
call's locks (below) comes first, and carries the `SET` of the read after it. The PostgreSQL adapter and Superset mode
send no such cast and are unchanged. Which types DuckDB reads through a cast is how DuckDB 1.5.4, the release `uv.lock`
pins, reads them, and a test holds it to that, so a DuckDB that reads them otherwise fails it. mnemiq needs DuckDB 1.5.4
or a later 1.x: its checks rest on how that release reads and plans, and its tests have run on none older.

**What mnemiq holds on a Postgres source while a statement sent through DuckDB is checked and run.** Before it checks a
statement, a call takes the lock a read takes (`ACCESS SHARE`) on every table, view, materialized view and foreign table
the statement could read, with a view's tables and a table's partitions and children, and on the table a statement sent
alone writes values to, on its own connection, and keeps it until it ends. So what the check read of a table and its
columns holds until the statement has run, and a statement that comes while a table it reads, itself or through a view,
is being migrated waits for that and reads every row of the table as the migration left it. Ordinary reads and writes of
other clients are not held up. A change that needs a table to itself -- `ALTER TABLE`, `DROP`, `TRUNCATE`, `REFRESH
MATERIALIZED VIEW` -- waits for the calls reading that table to end, as it waits for any reader. This holds a table and
its columns, and not what an enum or a composite type is made of: `ALTER TYPE` does not wait for a read of a column of
the type. A read that runs while a type it reads is changed can fail, or give values under both the old labels and the
new. Change such a type while nothing reads it, or read again after. Nor does it hold which tables stand beneath a
parent once the read has begun: a child or a partition can be attached meanwhile (`INHERIT`, `CREATE TABLE ...
INHERITS`, `ATTACH PARTITION` where there is no default partition), and the read can then have some of its rows and not
the others. Attach one while nothing reads the parent, or read again after. Whether a write may be sent to its table
(not an `UPDATE` or a `DELETE` of one that others inherit from, say) is asked once more right before it is sent, but for
an `INSERT` in a string of several statements or into a source that does not answer the check about its table (above); a
child attached after that, or, where the table could not be locked before anything else, in the moment before its lock,
is not noticed, and the write can change a row of the child's as well. Attach none while the parent is written.

A call waits half a second at a time for a table another session holds or waits for: then it gives back every lock it
has, and asks again, until its own time limit, or, without one, the statement time limit, runs out. It is then answered
as the source not answering, and its statement was not sent. Between two such waits it stands in no queue of the
source's, and it needs all its tables at once: beside sessions that lock them with hardly a break, a read or a write can
use up its time so. A later statement of a string of several holds the tables of those before it meanwhile, and waits in
one go to the same limit, where the whole string is rolled back. With neither (`enrich_statement_timeout_s` set to 0),
it asks until the table is given, so such a string and a migration of two sources can then wait for each other for good;
a `statement_timeout` or a `lock_timeout` of the source's own still ends that. A migration whose statements run each in
a transaction of its own is waited for one after another: where the table was changed since DuckDB read the source's
catalogue, the catalogue is read again and the statement checked again, each time it was, or another call had it read,
for as long as the call may wait; where nothing limits that, a hundred times at most, and for 30 seconds, counted anew
after each wait for the table. A call that gives up so is answered as the source not answering too, its statement not
sent, and may be sent again. DuckDB reads a large table in parts, on connections of its own, and one of those waits half
a second too: a change that arrives while a call reads such a table goes first, and the read is checked again and sent
once more, each table then read whole on the call's own connection, which is slower on a large table; a write is never
sent twice. Every connection to the source is opened with `lock_timeout` set to that half second, and a call's own
connection is given the source's own `lock_timeout` back before anything else, for its own reads of the catalogue and
for a write's wait for a row; one set tighter than half a second, by the role, the database or the connection's options,
is what each wait lasts, and one set looser is how long a call waits for a table in all. A `statement_timeout` of the
source's own that is tighter than that ends each such wait too, and the call asks again until its own limit; a later
statement of a string is ended by it, and the string with it. What a write leaves to the end of its transaction, a
deferred foreign key say, is checked right before the commit, within the same limit: PostgreSQL's commit is ended by no
time limit. The source is attached once more at start for this.

Which tables a statement could read is taken from its text first, as widely as it could mean: the table in the schema the
source is configured with, the one in `public`, and every table of the name in a schema whose name stands anywhere in
the text, whatever the case of its letters; in a federation, in the sources whose names stand in it. Every table of the
name, in every schema and source, where the text need not show which is read, as where a function is given a query or a
table's name as a string (`query`, `query_table`). A table in a schema the connecting role may not use is not waited
for; a statement that reads one, or writes to it, is refused.

Right before a statement is sent, whatever it is but a plain `EXPLAIN` or a `CALL pg_clear_cache()`, which read no row,
mnemiq has DuckDB plan the same text once more, an `ASOF JOIN` as a plain `JOIN` here too, in an empty database of its
own, in memory, which has the held tables with no row in them, the source's schemas and types the text names, what it
names in a SQLite file of a federation or in DuckDB's own memory, and nothing else: no other table of a source's, no
file and no server. A statement that plans there, over the tables its own plan reads, is sent: one that reads a column
by the name DuckDB makes of an `ASOF JOIN`'s text (`COLUMNS('ASOF')`) does not, and is refused. Where one does not, and
the source has a table of a name in it that the call does not hold, every table of the name is locked, once, and the
statement checked again; and else it is refused. What a call holds so are the relations whose rows its statement reads,
with what stands beneath them, and those it writes; but not the table an `INSERT` writes in a string of several
statements, nor one written in a source that does not answer the check about it (above), or does not let the role hold
it or see that it is held, which the log says. A view of a SQLite file is checked before that (below).

A name the source does not have is refused, as where its table was dropped or renamed since. The log says why; the
model is given the reason to repair the statement only where no access policy is in force, and an answer says only that
the source rejected the query, a write's too where its `EXPLAIN` is refused, before it. A write refused after that,
right before it would be sent, is answered so: that mnemiq refused it, and that nothing was written. A name written
with no schema has to be the table where such a name is looked up first, in the schema the source is configured with,
since a call can hold a table and not the absence of one: a table that only a schema of the source's called `main` has
is refused under its name alone, and read under its schema's. These are refused too, on every Postgres source read
through DuckDB:

- one of DuckDB's own views under its name alone, as `SHOW TABLES` and a `PRAGMA` over a table read them; a function of
  its PostgreSQL scanner that sends the source a query or reads a table by another way (`postgres_query`,
  `postgres_scan`), or that drops DuckDB's record of a source within another statement (`pg_clear_cache()`, which a
  `CALL` by itself may do), and a setting of that scanner read as a value; a read of the source's own `pg_catalog` or
  `information_schema`; and a file, named or given to `read_csv`, `read_parquet` or `read_json`;
- a statement that makes a view or a macro of DuckDB's, an `EXPLAIN ANALYZE`, an `EXECUTE` and a `DROP INDEX`; and, in a
  string of several statements, one that reads a temporary table made earlier in it, or that comes after a search path
  one of whose schemas has no catalog (`main` alone, in a federation);
- a query or a table's name given to a function as anything but one plain string in single quotes, or a name: put together
  in the statement (`query('SELECT ' || ...)`), written `$$...$$` or `E'...'`, a list of names, or a query that gives
  another as a string; and one that has the name of such a function in it, `query`, `query_table` or `histogram`, if only
  as a part of a table's or a column's (`query_table('app.query_log')`). The aggregate `histogram` counts as one of them:
  it is refused of anything but a column (`histogram(id + 1)`), and of a column so named (`histogram(query_id)`);
- on a single source, a table outside the schema the source is configured with, `app."Orders"` say, whose name differs in
  the case of its letters alone from that of one in that schema or in one called `main`; there and in a federation of one
  PostgreSQL source, one in a schema called `main` whose name differs so from that of one in `public`, one whose name
  differs so from that of one in any other schema, where a later statement of a string, or a query or a name given as a
  string, names it, and one named with its catalog alone, beside one in `main` in such a federation, or in `public` on a
  single source, which is read with its schema written. With two PostgreSQL sources in the federation each is read;
- one that begins or ends a transaction (`BEGIN`, `COMMIT`, `ROLLBACK`), and the string it stands in: each call is one;
- a statement too large to be planned in the 64 MB that empty database is given: tens of megabytes of values, say;
- a function or a type of a DuckDB extension mnemiq does not load, `host()` and a cast to `INET` among them: a column of
  a type DuckDB has none of its own for is read as the text PostgreSQL casts it to, an `inet`'s with its netmask
  (`10.0.0.1/32`), and is compared with that text;
- a column of a `numeric` DuckDB has no decimal for, or of a type it takes for another (above);
- a table with a column of a composite type two of whose fields differ in the case of their letters alone, or that holds
  one such, or of more than 165 types within one another, an array counted as one, whatever is read of it or written to
  it;
- beside a table of the name in a schema the role may not use, a statement whose plan, as DuckDB makes it before it
  optimizes it, reads that one, though it would give no row of it (`WHERE false AND ...`); and where such a schema's
  name is `public` but for the case of its letters, every statement over the table of that name in `public`.

Once the sources of an adapter with a Postgres source, or of SQLite files alone, are attached, mnemiq turns DuckDB's
external access off on its connection, for good, as it does over a DuckDB file that is not trusted (above). That stops
DuckDB's own reading and writing of files for a statement (`COPY`, `IMPORT`, `read_csv`) and its installing and loading
of extensions (`INSTALL`, `LOAD`), those DuckDB would load by itself among them: a cast to `INET` is refused.

**What a view of a SQLite file may read.** A statement that reads a view of a SQLite file through DuckDB is checked by
the view's text as by its own, and refused before anything is sent where the view is not taken: beside a PostgreSQL
source, in a federation of SQLite files alone, and for a single SQLite file. Whatever the file's own list does not say
is a table, an index or a trigger counts as a view. Not taken is a view whose text reads anything but tables and views
of that file and values it gives itself: the file's own `sqlite_master`, `pragma_table_info` and a full-text table
called as a function (`notes('word')`) are none of these; one that calls a function of DuckDB's that SQLite does not
have (`current_setting`, `median`), or says one with no parenthesis (`current_user`; `CURRENT_DATE`, `CURRENT_TIME` and
`CURRENT_TIMESTAMP` too, which SQLite gives in UTC and DuckDB in the time zone of the machine, or from a column called
so, but where DuckDB leaves the whole view to SQLite, as for a comparison with a text column), has `glob` before a
parenthesis (`glob('a*', name)` or `name GLOB ('a*')`, for `name GLOB 'a*'`), or has a name with columns in its `WITH`
that is such a function's (`WITH year(y) AS ...`); one that casts to a type DuckDB does not have (`CLOB`, `NUMBER`), or
compares by `COLLATE RTRIM`; one written as DuckDB does not read it (`FROM [name]` for `FROM "name"`), or reads as
another join (`FROM a asof JOIN b`, where SQLite reads the table `a` under the name `asof`, and so with `positional`,
`semi` or `anti`), or with a space of Unicode's in it, a no-break or an ideographic one say, and a `/* */` or a `$`
before its query; and one that reads itself, or a view that is not taken, or is made of others more than 100 deep, or of
more than 1,000. A column of a view written `[name]` is a list of one value to DuckDB, which answers it so, where SQLite
answers the value.

Over SQLite files alone each call is one transaction, so one string of statements writes to one file, and where one of
them fails nothing of it is written. Refused there, whether a file has a view or not:

- a statement that makes a view or a macro, in DuckDB's own memory or in a file, and a call of `sqlite_attach`, which
  makes views of the tables of the file it is given;
- one that begins or ends a transaction of its own (`BEGIN`, `COMMIT`, `ROLLBACK`);
- an `EXPLAIN ANALYZE` of anything but a read or a write of rows;
- one that gives a table function of DuckDB's, or a macro of its own that holds a query (`format_type`), anything but one
  plain string, one plain name or nothing first, as what it may read or run would show nowhere (`query('SELECT ' ||
  ...)`), and any call of `json_execute_serialized_sql` or of `json_serialize_plan`, beside a PostgreSQL source too, as
  they run or plan a query they are given as text. This is not asked of `range`, `generate_series`, `unnest`,
  `json_each`, `json_tree` and `glob`, nor of one whose name is that of a function of values too, such as `repeat`
  and `histogram`, which are checked where a file has a view;
- an `INSERT` that says `DEFAULT` for a column, or a `MERGE` with one, as DuckDB would work the default out by the
  file's own text; beside a PostgreSQL source too, where it names a SQLite file. Leave the column out, and SQLite fills
  it. (Where a default of the table calls a function DuckDB does not have, or not for such arguments, as
  `datetime('now')` and `strftime('%Y', 'now')` do, every `INSERT` and `UPDATE` of that table through DuckDB fails,
  whichever columns it gives.) An `INSERT` in one string with a statement that says `DEFAULT` for another reason, a
  `CREATE TABLE` say, is refused with it: send the two apart.

Any other statement is sent as it is, but for one that DuckDB does not say the tables of ahead, where a file has a view:
a write to that file, or one that reads it; a read of a view of DuckDB's own under its name alone, as `SHOW TABLES`,
`SHOW ALL TABLES` and a `DESCRIBE` of nothing are; a `PRAGMA`; and one that calls a function given a query or a table's
name as a string. Those are checked as beside a PostgreSQL source, and what is refused there is refused here: such a
view of DuckDB's own (`duckdb_tables`, `pg_class`) and `information_schema`, while the function `duckdb_tables()` is
answered; an `EXPLAIN ANALYZE`; a `PIVOT` that does not list its values; and a temporary table read in the string that
makes it. `USE` and `ANALYZE` fail there, as DuckDB explains neither, and a `CHECKPOINT` of a single file fails with a
view or without.

A write to a file that has a view can be answered `database is locked` while others keep writing to that file, most
often where the file keeps a write-ahead log: nothing was written, and it can be sent again. While another process
writes a file that keeps its journal beside it, a read of that file waits, a second at a time; after five seconds it is
answered `database is locked` too, and can be sent again. A call holds the file while it checks the views it reads, so
reads of a view that follow one another at once wait more often than reads of a table. Reads of a file that keeps a
write-ahead log (`PRAGMA journal_mode = wal`) do not wait.

The role needs nothing it does not need to read: `SELECT` on the whole table where it has it, and otherwise the same
lock is taken through `USAGE` on the schema alone; so a table granted by columns, a materialized view and a foreign
table are read as before. A string of several statements is one transaction, whose later statements read what its first
did: one whose table was changed in between is refused, as is one DuckDB would have to read the source's catalogue again
for while other calls of the adapter are under way; the string may be sent again.

mnemiq reads a source with the rights of the role its connection string names, and nothing else on the source needs more
for it. Grant that role `USAGE` on the schemas it reads and `SELECT` on their tables; the role that owns a schema mnemiq
reads needs no `CREATE` on the database.

**A source that cannot be connected to** is named in errors by where it is, never by its connection string:
`<connection string withheld: host=… port=… dbname=…>` for a PostgreSQL DSN libpq's parser reads. A PostgreSQL DSN it
cannot read is declined before any connection is made, quoting none of it, and every Oracle connect string the driver
quotes is withheld with the rest of that message. No
connection string or password reaches an error's text, any exception in its chain, an attribute one of them keeps, a
log line, a refusal, an answer or a record; and where a connection is made, the driver's own traceback frames are
cleared of their locals. mnemiq still holds each source's connection string in memory, as any client of a database
does, so a tool that captures the local variables of a traceback's frames, as some error trackers can, would capture
it from mnemiq's own frames. Configure such a tracker not to capture frame locals, or to scrub them.

### The store and what built it

| Setting | Default | What it does |
|---|---|---|
| `store_path` | `"mnemiq.duckdb"` | The DuckDB file holding the semantic store. |
| `control_dsn` | unset | A Postgres database for the shared cache and the store's version pointer. A running server (`mnemiq serve`, over HTTP or stdio) reads the pointer from a thread of its own every 2 s and installs a newly published snapshot, so no request reads the version pointer; `/healthz` says whether the watcher is running and how long since it last confirmed the published snapshot; if it stops, reads keep serving the snapshot installed and writes are refused, as through an outage. While it cannot, reads (an ask, the schema, the opening screen) keep serving the snapshot installed, and a write is refused before it is sent once its latest read failed or its last success is more than 30 s old. A one-shot command (`mnemiq ask`, `mnemiq write`) reads the pointer itself, and is refused when the database does not answer. mnemiq waits at most 5 s to connect and gives up on a silent connection by TCP keepalives; the database's own waits are bounded by the control role's `statement_timeout` and `lock_timeout`, so set them (`ALTER ROLE <role> SET lock_timeout = '5s'`, and the same for `statement_timeout`). |
| `embed_model` | `"openai.text-embedding-3-small"` | The embedding model. It stays with the deployment, since the store's index was built with it. |
| `embed_base_url` | unset | The embedding endpoint; unset uses the chat endpoint. |
| `embed_api_key` | unset | The embedding endpoint's key; unset uses the chat key. |
| `enrich_facts` | `false` | An experimental enrichment phase that adds table facts to the store. |
| `enrich_examples` | `false` | An experimental enrichment phase that adds verified examples to the store. |
| `enrich_statement_timeout_s` | `600.0` | Seconds each statement `mnemiq enrich` sends to a source may run before it is cut, in either profile mode; 0 for no limit. A cut statement costs its table's profile (in statistics mode an `exact_tables` table keeps its estimate) or one grounding or value-index item, and enrich names what it cut. On a Postgres source it is also the connection's statement timeout, unless the DSN or `PGOPTIONS` sets its own. See [oracle-deployment.md](oracle-deployment.md). |
| `enrich_concurrency` | `1` | Description calls `mnemiq enrich` runs at once against the model server, across the chunks of every table, so a wide table's chunks do not wait in a row. 1 describes one chunk after another. **Above 1 trades coverage for speed:** measured on a five-table, 1,527-column schema with a 27B model on vLLM (`--max-num-seqs 4`), three runs at each setting, four calls at once described 3.2 times as fast and about 5% fewer columns (1,234 against 1,312 on average), the shortfall on its 965-column table. A separate instrumented run of that table alone, one run at each setting, found no reply cut, none retried and every column returned, the undescribed ones left blank by the model, and showed no shortfall, so the cause is not settled. Set it to the number of requests your server runs at once when enrich time matters more than every column's description. A call that never answers ends on the client's request timeout (openai's default: 600 s, 2 retries), and enrich waits for it. Interrupted (Ctrl-C), enrich starts no further chunk, split or attempt; each of the at most `enrich_concurrency` calls already in flight finishes, its own follow-up request and the client's retries included, within that timeout. |
| `dictionary_path` | unset | A data dictionary's JSON file, which grounds what codes mean. See [grounding.md](grounding.md). |
| `metrics_path` | unset | The operator's metrics file: metrics, dimensions and relationships this deployment defines, read at enrich and never certified. See [metrics.md](metrics.md). |
| `ontology_records_path` | unset | Ontology records' JSON file, which binds code schemes and grounds bare codes. |
| `definition_index_max_concepts` | `500` | The most concepts per scheme in the index enrichment builds for grounding definitions. |
| `corrections_path` | unset | The file `mnemiq feedback` keeps corrections in; unset puts `corrections.json` beside the store. See [corrections.md](corrections.md). |
| `binding_suggestions_path` | unset | Where enrichment writes its suggested ontology bindings; unset puts them beside the store. |

### Keys

Keys are never written in a profiles file; a profile names the variable that holds its key instead.

| Setting | Default | What it does |
|---|---|---|
| `llm_api_key` | unset | The chat endpoint's key. |
| `verify_api_key` | unset | The judge's key; unset uses the chat key. |
| `metric_api_key` | unset | The metric step's key; unset uses the chat key. A profile that moves the step's endpoint names its own with `metric_api_key_env`. |

### The verifier

| Setting | Default | What it does |
|---|---|---|
| `verify_override` | unset | `0` turns the verifier off in every mode, `1` sets every mode to `full`; unset keeps each mode's own level. |
| `verify_judge` | `false` | Runs the model judge on the evaluation path. |
| `verify_fail_closed` | `true` | When the judge cannot be reached, the answer stops as a failure instead of going out unchecked. |

### Verity

| Setting | Default | What it does |
|---|---|---|
| `verity_records_url` | unset | The endpoint for certified records, ending `/api/semantic/records/open`. It carries no `since` or `cursor` parameter: the pull sets both itself, and refuses a URL that carries either. |
| `verity_watermark_path` | unset | Where the incremental pull keeps its watermark and the records it has; unset puts it beside the store. One pull of this file runs at a time: a pull holds a lock on `<this file>.lock`, beside it, from before it reads this file until it ends, and another pull of it, in this process or another, waits for it, saying so, with no deadline of its own, and reads this file as the first left it. Where the lock cannot be taken, nothing is pulled: a warning, and no certified set, so `mnemiq enrich` fails; but a pull that cannot take the lock because this file's directory is missing or read-only goes on without it and writes nothing here (where the lock file is there already, a pull takes it, read-only directory or not; one this account cannot write is opened for reading, which a local file system locks; it cannot be locked so on a network one, such as NFS, nor opened at all where this account cannot read it: the pull is then refused in a writable directory, and goes on without the lock, writing nothing, in a read-only one). The lock is taken with `flock`, through Python's `fcntl` module, which only POSIX systems (Linux, macOS) have: on Windows a pull cannot take it, and is refused wherever this file's directory exists. A records URL with a query parameter named like a credential (`token`, `key`, `sig` and the like, by name alone, so `design` and `scope_key` too) is pulled in full every time and keeps nothing here, so the file never holds a credential; with no last-known set to fall back on, `mnemiq enrich` then fails while Verity cannot be reached, where a cached URL falls back on the records it last pulled. A cached record whose envelope and payload name different objects is replaced when a delta serves it corrected under the same type and envelope id, and nothing after it under them, and completes, or when a full pull completes without serving such a record; the pull asks for that full pull itself when its delta serves no such record, so a delta that serves the correction and then fails leaves the record to that full pull. A pull that serves such a record refuses the set, and where this file holds a readable record under its type and envelope id, records it here after that one, its watermark unchanged; a pull that cannot replace the cache refuses it naming this file. A record Verity serves that the engine cannot read is dropped and reported, and the rest laid, where no readable version of it is held; where this file, or the same pull earlier, holds a readable version under the same type and envelope id, the pull refuses the set, whether or not it completes and whatever it serves after it under them, and where this file holds the readable version, it records the other here after it, its watermark unchanged. Where this file holds such a version after a readable one, so recorded or as one an earlier engine wrote from a full pull can, it is replaced, or the set refused naming it, as for a record whose envelope and payload name different objects. Under each type and envelope id this file holds a readable record under, a refused pull records here the last version it serves there that the engine cannot read or whose envelope and payload name different objects, after the readable record and in the place of any such version this file held there, so this file holds the latest refused; where it holds that version there already, after the readable record, nothing is written. Each type and envelope id lays one record, the last served or kept here. A page holding a record whose type and envelope id are not both strings is a page that failed. |
| `verity_page_size` | `500` | Records asked for per page; 0 pulls everything in one request. |
| `verity_full_resync_after_secs` | `86400` | Seconds before the certified records are pulled again in full, which is the only way a withdrawn record leaves. |
| `verity_traces_url` | unset | Where answer traces are sent; unset sends none. |
| `verity_trace_send_text` | `false` | Traces also carry the question, the SQL, the answer and any decline's message. |
| `verity_trace_send_identity_detail` | `false` | Traces also carry the caller's email, roles, groups and attributes. |
| `verity_trace_send_rows` | `false` | Traces also carry the result rows: the data itself. |
| `verity_token_url` | unset | The OAuth2 token endpoint for the client-credentials grant. |
| `verity_client_id` | unset | The service client's id. |
| `verity_client_secret` | unset | The service client's secret, shown only to the token endpoint. |

### Running the deployment

| Setting | Default | What it does |
|---|---|---|
| `profiles_path` | unset | The profiles file. Unset, the deployment's settings run as one profile named `default`. |
| `mode_settings` | unset | Per-mode settings as JSON, when there is no profiles file. |
| `default_mode` | unset | The mode for a request that names none. Unset, it is `thinking`. |
| `max_question_chars` | `4000` | The longest question answered, in characters. A longer one is declined before anything is sent to a model, never cut. |
| `ack_advisories` | unset | Boot advisories to log quietly, comma-separated as `advisory:verdict`. A changed verdict still warns. |
| `acme_data_dir` | unset | The ACME test dataset's directory, for tests. |
| `answer_log_path` | unset | Where each answer's record goes, one JSON line each: profile, version, model and engine commit, with no question, SQL or rows. Unset puts it beside the store; `off` writes none. |
| `answer_log_text` | `false` | The answer log also holds the question and the SQL. Rows are never logged. |
| `engine_commit` | unset | The engine's commit, for a build with no git checkout to read it from. Stamped on every answer. |

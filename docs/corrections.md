# Corrections

When mnemiq answers a question wrongly, or declines one it could have answered, someone who knows the data can write the
SQL that answers it. `mnemiq feedback` keeps that SQL, once it passes the engine's own checks, for a person to approve.

An approved correction can then be shown to the model when someone asks a closely related question. **That is off until
you set how alike is close enough,** and [it has been measured](#what-it-did-when-measured) on one model and one
embedder. A correction is never an answer: the model reads it and writes its own SQL, which passes every check it does
today.

## Give a correction

```bash
mnemiq feedback --question "How much was claimed in 2025?" \
  --sql "SELECT sum(amount) FROM claim WHERE year = 2025" --by ada
```

The SQL is held to what a question's own SQL is held to: one `SELECT`, over tables and columns the snapshot holds, with
no total a join has multiplied, and no filter on a value missing from a column whose values mnemiq keeps. It is then run,
and has to return a row. If it does not pass, nothing is kept and the command says why. (A table profiled from Oracle's
statistics is not read: SQL over one is planned and not run.)

`--by` says who is giving it, and defaults to `MNEMIQ_PRINCIPAL`. `--note` is for whoever approves it. The question and
the SQL as it was checked, less the engine's own row limit, are also added to `eval-cases.json` beside the corrections,
or to the file `--golden` names, so you can ask it again later and compare. That file is a
[question file](sweeps.md#the-question-file) for `mnemiq sweep`, over any source; `mnemiq eval --golden` reads it too,
over the PostgreSQL source `MNEMIQ_PG_DSN` reaches, and refuses a case whose source is not `MNEMIQ_SOURCE_ID`. Running
the cases puts each question to the model, as anyone asking it would; the SQL is run beside it, and the two results
compared. Retiring a correction leaves its case there.

## Approve or retire it

```bash
mnemiq corrections list            # every correction: its state, who gave it, who approved it
mnemiq corrections list --check    # and whether each still passes against the source
mnemiq corrections approve fb-1a2b3c4d5e6f --by bo
mnemiq corrections retire fb-1a2b3c4d5e6f
mnemiq corrections apply           # put the approved ones in the snapshot, and take out the rest
```

- Approving checks the SQL again, since the schema may have moved on. The person who gave a correction may approve it;
  the file records both names.
- One question has one approved answer. Approving a second is refused until the first is retired. Where merging two
  copies of the file brings two together, the list marks both `AT ODDS`.
- SQL that reads a personal column (`pii`, `phi` or any other level) and holds a written value may name a person, as
  `WHERE name = '...'` does, and its question with it. Approving one asks for `--yes`: read both first. mnemiq does not
  work out which value meets which column, so it asks about some that name nobody.

## Show them to the model

Answers are written from the snapshot `mnemiq enrich` saves, so a correction is laid in it first, and shown second.

1. **Lay them.** `mnemiq corrections apply` lays the approved ones in the latest snapshot and makes its index again,
   as `mnemiq build` does. It calls no model but the embedder. `mnemiq enrich` lays them too, and `mnemiq build` then
   indexes them. Each is checked as it is laid, and one that no longer passes is left out and named; it stays in the
   file for you to mend. The reason is given without what the SQL or your data holds, and `mnemiq corrections list
   --check` gives it whole. A question a certified example already answers is left to that.

   `apply` changes the snapshot and its index together or not at all: where the source or the embedder does not answer,
   or somebody changes the file or the snapshot meanwhile, both stay as they were. Where the control database is what
   does not answer, both are saved and the replicas are not told: run `mnemiq build`.

   **The embedder is sent the question of every approved correction as it is indexed, whether or not step 2 is taken.** So
   leave out of a question what the embedder should not read, a person's name for one. `approve` asks for `--yes` by what
   the SQL holds, not by what the question says.
2. **Say how alike is close enough.** Set `corrections_min_similarity`, in a profile or as
   `MNEMIQ_CORRECTIONS_MIN_SIMILARITY`, to a number between 0 and 1: how alike a corrected question must be to the one
   asked. **With the bge-m3 embedder, try `0.75` first.** The number depends on the embedder: with another one, try a few
   on your own questions, as a [sweep](sweeps.md) does. A question a sweep grades is not shown its own correction.
3. **Load the snapshot,** as after any `mnemiq build`: a running server picks it up by itself where
   `MNEMIQ_CONTROL_DSN` is set, and after a restart where it is not.

The model is shown the closest 5 at most, under the certified definitions and measures, and told that those win where
they differ. **A person's access decides which:** one whose SQL reads a table they are not granted, a table whose rows are
filtered for them, or a column they do not read as it is, is not shown, neither its SQL nor its question. A correction's
question is never offered as a starter question.

Retiring a correction does not reach a snapshot it was laid in: run `mnemiq corrections apply` after it.

## What it did when measured

On 890 questions of the BIRD benchmark's development set, over 11 databases, with Qwen2.5-Coder-32B in `instant` mode
and the bge-m3 embedder, three runs each. The corrections were the questions the model had not got right in an earlier
run, with the benchmark's own SQL, and no question was shown its own. Of a hundred questions:

| `corrections_min_similarity` | Right | Wrong | Declined or failed | Questions shown any |
|---|---|---|---|---|
| unset | 52.9 | 22.9 | 24.2 | 0 |
| `0.75` | 58.2 | 21.0 | 20.7 | 31 |
| `0.64` | 61.1 | 22.2 | 16.7 | 74 |

- **At `0.75` it helped by the rule set before the run:** 5.3 more right (95% interval 3.6 to 7.1), and 1.9 fewer wrong
  (0.4 to 3.4 fewer), where up to 3 more wrong would have been accepted.
- **At `0.64` more answers were right than at `0.75`, and more were wrong.** The extra wrong ones were on the
  questions that had no correction of their own, nearly all of which the model had got right before: there, `0.64` added
  about 2 in a hundred, and `0.75` showed no rise. That split was looked at after the run, so take it as a hint.
- **Your own data may differ.** The benchmark's questions were written by one group of people and resemble each other, and
  each database held 10 to 64 corrections. By database, right answers ranged from 1 fewer in a hundred to 13 more.

The run's records are not in this repository.

## The file

Corrections are in one JSON file, `corrections.json` beside the store, or wherever `MNEMIQ_CORRECTIONS_PATH` says. It can
be read, reviewed and kept in version control. It holds questions and SQL as people wrote them, values included, so keep
it where your data's readers are the only readers.

A file mnemiq cannot read as written is refused whole, with the reason, and never written over. Two commands that
change it at once take turns, by the empty `corrections.json.lock` beside it.

In [Superset mode](superset.md) corrections are neither kept nor shown: that mode shows the model no example, because a
correction's SQL can hold a value read outside Superset's own row rules.

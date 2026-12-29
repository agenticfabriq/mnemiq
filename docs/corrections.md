# Corrections

When mnemiq answers a question wrongly, or declines one it could have answered, someone who knows the data can write the
SQL that answers it. `mnemiq feedback` keeps that SQL, once it passes the engine's own checks, for a person to approve.

**Corrections are kept, not used.** This version does not show them to the model, so no answer changes because of one.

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
```

- Approving checks the SQL again, since the schema may have moved on. The person who gave a correction may approve it;
  the file records both names.
- One question has one approved answer. Approving a second is refused until the first is retired. Where merging two
  copies of the file brings two together, the list marks both `AT ODDS`.
- SQL that reads a personal column (`pii`, `phi` or any other level) and holds a written value may name a person, as
  `WHERE name = '...'` does, and its question with it. Approving one asks for `--yes`: read both first. mnemiq does not
  work out which value meets which column, so it asks about some that name nobody.

## The file

Corrections are in one JSON file, `corrections.json` beside the store, or wherever `MNEMIQ_CORRECTIONS_PATH` says. It can
be read, reviewed and kept in version control. It holds questions and SQL as people wrote them, values included, so keep
it where your data's readers are the only readers.

A file mnemiq cannot read as written is refused whole, with the reason, and never written over. Two commands that
change it at once take turns, by the empty `corrections.json.lock` beside it.

In [Superset mode](superset.md) corrections are not kept: that mode shows the model no example, because a correction's
SQL can hold a value read outside Superset's own row rules.
